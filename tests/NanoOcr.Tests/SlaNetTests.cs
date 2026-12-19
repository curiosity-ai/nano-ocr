using System.Text.Json;
using NanoOcr.Imaging;
using NanoOcr.Onnx;
using NanoOcr.Tables;

namespace NanoOcr.Tests;

/// <summary>
/// SLANet_plus (<see cref="SlaNet"/>) against the Python prototype in
/// tools/slanet, run by tools/reference/dump_slanet.py into tests/fixtures/slanet: the model input byte for byte, the
/// model's outputs (this library's interpreter, the decoder an ONNX <c>Loop</c>) against onnxruntime, the decoded tokens
/// and cell boxes, the matcher, the HTML and the gate, and whole pages.
/// </summary>
public sealed class SlaNetTests
{
    internal static string ModelPath()
    {
        for (DirectoryInfo? d = new(AppContext.BaseDirectory); d is not null; d = d.Parent)
        {
            string p = Path.Combine(d.FullName, "src", "NanoOcr.Models", "SlaNet", SlaNet.FileName);
            if (File.Exists(p)) return p;
        }

        throw Xunit.Sdk.SkipException.ForSkip("slanet_plus.onnx not found");
    }

    internal static readonly Lazy<SlaNet> Model = new(() => new SlaNet(new ModelProvider(), ModelPath()));

    public static TheoryData<string> Crops()
    {
        var d = new TheoryData<string>();
        string? dir = TestData.Fixtures is null ? null : Path.Combine(TestData.Fixtures, "slanet", "crops");
        if (dir is not null && Directory.Exists(dir))
            foreach (string f in Directory.GetFiles(dir, "*.npz").Order(StringComparer.Ordinal)) d.Add(Path.GetFileNameWithoutExtension(f));
        else d.Add("none");
        return d;
    }

    /// <summary>Input, outputs and decode against onnxruntime on the prototype's crops (research tables; local only).</summary>
    [Theory]
    [MemberData(nameof(Crops))]
    public void ModelMatchesOnnxRuntime(string crop)
    {
        string f = TestData.RequireFixture(Path.Combine("slanet", "crops", crop + ".npz"));
        var want = Npz.Load(f);
        var tokens = JsonDocument.Parse(File.ReadAllText(Path.ChangeExtension(f, ".json"))).RootElement.GetProperty("tokens")
            .EnumerateArray().Select(e => e.GetString()!).ToList();
        Tensor g = want["gray"];
        var gray = new GrayImage(g.Shape[1], g.Shape[0], [.. g.ToLongArray().Select(v => (byte)v)]);
        Tensor x = SlaNet.Preprocess(gray);
        ReadOnlySpan<float> wx = want["x"].Floats;
        Assert.Equal(wx.Length, x.Length);
        for (int i = 0; i < wx.Length; i++) Assert.True(x.Floats[i] == wx[i], $"input differs at {i}: {x.Floats[i]} vs {wx[i]}");
        var (loc, probs) = Model.Value.Raw(x);
        Assert.Equal(want["loc"].Shape, loc.Shape);
        Assert.Equal(want["probs"].Shape, probs.Shape);
        float dl = MaxDiff(loc.Floats, want["loc"].Floats), dp = MaxDiff(probs.Floats, want["probs"].Floats);
        SlaNetStructure s = SlaNet.Decode(loc.Floats, probs.Floats, loc.Shape[1], probs.Shape[2], gray.Width, gray.Height);
        TestContext.Current.TestOutputHelper?.WriteLine($"{crop}: {gray.Width}x{gray.Height}, {loc.Shape[1]} steps, max |loc - ort| {dl:E2}, |probs - ort| {dp:E2}");
        Assert.True(dl < 1e-3 && dp < 1e-3, $"loc {dl}, probs {dp}");
        Assert.Equal(tokens, s.Tokens);
        ReadOnlySpan<float> wb = want["boxes"].Floats;
        Assert.Equal(want["boxes"].Shape[0], s.Boxes.Count);
        for (int k = 0; k < s.Boxes.Count; k++)
            for (int j = 0; j < 4; j++)
                Assert.True(System.Math.Abs(s.Boxes[k][j] - wb[k * 4 + j]) <= 1, $"cell {k}: {string.Join(",", s.Boxes[k])} vs {wb[k * 4 + j]}");
        x.Release();
        loc.Release();
        probs.Release();
    }

    internal static float MaxDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = System.Math.Max(m, System.Math.Abs(a[i] - b[i]));
        return m;
    }

    public static TheoryData<string> TableDocuments() =>
        ["digital", "multipage_g4", "page_rotated", "page_skewed", "page_two_column", "scanned", "synth_table"];

    private static readonly Dictionary<string, List<(int Index, Page Page)>> Converted = [];

    /// <summary>The C# pipeline (this library's interpreter) with SLANet on and the page images kept, once per document.</summary>
    private static List<(int Index, Page Page)> Convert(string doc)
    {
        lock (Converted)
        {
            if (Converted.TryGetValue(doc, out var r)) return r;
            // the Myna OCR models replayed (Python's outputs, so the segments are Python's to the bit), SLANet interpreted
            var replay = new SlaNetReplay(doc, TestData.RequireModels());
            var conv = new Converter(replay.ModelDir, new NanoOcrOptions { Threads = 1, Reference = true, SlaNet = true, SlaNetModel = ModelPath(), KeepImages = true, Provider = replay });
            return Converted[doc] = [.. conv.Convert(PipelineParityTests.DocumentPath(doc))];
        }
    }

    /// <summary>The corpus trace replayed for the Myna OCR models; SLANet (not in the trace) run by the interpreter.</summary>
    private sealed class SlaNetReplay(string doc, string models, string traceRoot = "trace") : ReplayModels(doc, models, traceRoot)
    {
        protected override IModelSession OpenFile(string path) =>
            Path.GetFileName(path) == SlaNet.FileName ? new ModelProvider().Open(path) : base.OpenFile(path);
    }

    private static JsonElement Fixture(string doc) =>
        JsonDocument.Parse(File.ReadAllText(TestData.RequireFixture(Path.Combine("slanet", doc + ".json")))).RootElement;

    private static List<string> Strings(JsonElement a) => [.. a.EnumerateArray().Select(e => e.GetString()!)];

    private static List<int> Ints(JsonElement a) => [.. a.EnumerateArray().Select(e => e.GetInt32())];

    private static List<float[]> Boxes(JsonElement a) => [.. a.EnumerateArray().Select(b => b.EnumerateArray().Select(v => (float)v.GetDouble()).ToArray())];

    /// <summary>Decode on onnxruntime's outputs for every corpus table: the prototype's tokens and cell boxes exactly.</summary>
    [Theory]
    [MemberData(nameof(TableDocuments))]
    public void DecodeMatchesPrototype(string doc)
    {
        JsonElement f = Fixture(doc);
        var arrays = Npz.Load(TestData.RequireFixture(Path.Combine("slanet", doc + ".npz")));
        int k = 0;
        foreach (JsonElement t in f.GetProperty("tables").EnumerateArray())
        {
            Tensor loc = arrays[$"loc_{k}"], probs = arrays[$"probs_{k}"];
            int[] rect = [.. Ints(t.GetProperty("rect"))];
            SlaNetStructure s = SlaNet.Decode(loc.Floats, probs.Floats, loc.Shape[1], probs.Shape[2], rect[2] - rect[0], rect[3] - rect[1]);
            Assert.Equal(Strings(t.GetProperty("tokens")), s.Tokens);
            List<float[]> want = Boxes(t.GetProperty("boxes"));
            Assert.Equal(want.Count, s.Boxes.Count);
            for (int c = 0; c < want.Count; c++)
                Assert.Equal(want[c], new float[] {s.Boxes[c][0] + rect[0], s.Boxes[c][1] + rect[1], s.Boxes[c][2] + rect[0], s.Boxes[c][3] + rect[1]});
            k++;
        }
    }

    /// <summary>
    /// The stage on every corpus table, from the page the C# pipeline reads: the crop rectangle and the model input byte
    /// for byte (upright frames: the page image is the frame), the model's tokens; then, from the prototype's own
    /// structure, the units, their texts, the HTML before and after the empty-row drop and the gate, exactly.
    /// </summary>
    [Theory]
    [MemberData(nameof(TableDocuments))]
    public void StageMatchesPrototype(string doc)
    {
        JsonElement f = Fixture(doc);
        var arrays = Npz.Load(TestData.RequireFixture(Path.Combine("slanet", doc + ".npz")));
        var pages = Convert(doc);
        var log = TestContext.Current.TestOutputHelper;
        int k = 0;
        foreach (JsonElement t in f.GetProperty("tables").EnumerateArray())
        {
            Page page = pages[t.GetProperty("page").GetInt32()].Page;
            List<int> ids = Ints(t.GetProperty("segs"));
            int[] rect = [.. Ints(t.GetProperty("rect"))];
            Block? bl = page.Blocks.FirstOrDefault(b => b.Segs.Order().SequenceEqual(ids));
            bool frame = page.Image is { } im && im.Width == page.Width && im.Height == page.Height && page.Rotation == 0 && !page.Timings.ContainsKey("deskew_deg");
            if (frame && bl is not null)
            {
                Assert.Equal(rect, SlaNetTables.CropRect(page.Width, page.Height, bl, page.Segs));
                var crop = new GrayImage(rect[2] - rect[0], rect[3] - rect[1]);
                for (int y = 0; y < crop.Height; y++)
                    page.Image!.Pixels.AsSpan((rect[1] + y) * page.Width + rect[0], crop.Width).CopyTo(crop.Pixels.AsSpan(y * crop.Width));
                Tensor x = SlaNet.Preprocess(crop);
                ReadOnlySpan<float> wx = arrays[$"x_{k}"].Floats;
                for (int i = 0; i < wx.Length; i++) Assert.True(x.Floats[i] == wx[i], $"{doc} table {k}: input differs at {i}");
                Assert.Equal(Strings(t.GetProperty("tokens")), Model.Value.Read(crop).Tokens);
                x.Release();
                log?.WriteLine($"{doc} table {k}: rect, input and tokens equal");
            }

            k++;
        }

        int n = 0;
        foreach (var (pj, (_, page)) in f.GetProperty("pages").EnumerateArray().Zip(pages))
        {
            foreach (JsonElement b in pj.GetProperty("tables").EnumerateArray())
            {
                List<int> ids = Ints(b.GetProperty("segs"));
                JsonElement t = f.GetProperty("tables").EnumerateArray().First(e => Ints(e.GetProperty("segs")).SequenceEqual(ids.Order()));
                List<string> tokens = Strings(t.GetProperty("tokens"));
                List<float[]> cells = Boxes(t.GetProperty("boxes"));
                List<SlaNetUnit> us = SlaNetTables.Units(page.Segs, ids);
                List<float[]> wantUnits = Boxes(b.GetProperty("units"));
                Assert.Equal(wantUnits.Count, us.Count);
                for (int u = 0; u < us.Count; u++) Assert.Equal(wantUnits[u], us[u].Box);
                Assert.Equal(Strings(b.GetProperty("texts")), us.Select(u => SlaNetTables.UnitText(page.Segs, u)).ToList());
                var m = SlaNetMatch.MatchAligned(tokens, [.. cells.Select(c => new double[] { c[0], c[1], c[2], c[3] })],
                    [.. us.Select(u => new double[] { u.Box[0], u.Box[1], u.Box[2], u.Box[3] })]);
                foreach (int c in m.Keys.ToList()) m[c] = SlaNetMatch.ReadingOrder([.. m[c].Select(j => us[j].Box)], m[c]);
                var wm = b.GetProperty("match").EnumerateObject().ToDictionary(p => int.Parse(p.Name), p => Ints(p.Value));
                Assert.Equal(wm.Keys.Order(), m.Keys.Order());
                foreach (var (c, l) in wm) Assert.Equal(l, m[c]);
                string h = SlaNetMatch.Html(tokens, m, [.. us.Select(u => SlaNetTables.UnitText(page.Segs, u))]);
                Assert.Equal(b.GetProperty("html").GetString(), h);
                Assert.Equal(b.GetProperty("html_dropped").GetString(), SlaNetMatch.DropEmptyRows(h));
                Assert.Equal(b.GetProperty("html_dropped").GetString(), SlaNetTables.Fill(tokens, cells, page.Segs, ids));
                Assert.Equal(b.GetProperty("gate").GetBoolean(), SlaNetTables.UseSlaNet(b.GetProperty("myna_html").GetString()!, h is { } ? SlaNetMatch.DropEmptyRows(h) : ""));
                n++;
            }
        }

        log?.WriteLine($"{doc}: {k} tables read, {n} matched and gated as the prototype does");
    }

    /// <summary>
    /// Whole pages with SLANet on against the prototype run where the stage runs (the end of <c>_blocks</c>, in the frame
    /// the page is read in): byte-identical. The prototype's own <c>render</c> fills cells after the page is assembled,
    /// from the segments mapped back to the page; that is the same on upright pages and is reported for the others
    /// (on <c>multipage_g4</c> p1, read turned, it matched frame cells against page segments and lost the table).
    /// </summary>
    [Theory]
    [MemberData(nameof(TableDocuments))]
    public void PagesMatchPrototype(string doc)
    {
        JsonElement f = Fixture(doc);
        var pages = Convert(doc);
        var wp = f.GetProperty("pages").EnumerateArray().ToList();
        Assert.Equal(wp.Count, pages.Count);
        for (int i = 0; i < wp.Count; i++)
        {
            string got = pages[i].Page.Html;
            Assert.Equal(wp[i].GetProperty("frame_html").GetString(), got);
            bool render = wp[i].GetProperty("final_html").GetString() == got, plain = wp[i].GetProperty("html").GetString() == got;
            TestContext.Current.TestOutputHelper?.WriteLine($"{doc} p{i}: {(plain ? "no table replaced" : "tables replaced")}, "
                + $"{(render ? "identical to" : "differs from")} the prototype's render()");
        }
    }

    /// <summary>
    /// The stage over a corpus that is not committed (OmniDocBench pages): every <c>&lt;doc&gt;.json</c> that
    /// tools/reference/dump_slanet.py wrote to the folder NANO_SLANET_EXTRA, converted with SLANet on (and the sideways
    /// fallback off, as Python reads) by replaying the Myna OCR models from NANO_SLANET_TRACES/&lt;doc&gt; when that is set,
    /// else by the interpreter, and compared with the prototype run where the stage runs (<c>frame_html</c>). Writes one
    /// line per page and table to the file NANO_SLANET_REPORT; never fails.
    /// </summary>
    [Fact]
    public void ExtraCorpus()
    {
        string? dir = Environment.GetEnvironmentVariable("NANO_SLANET_EXTRA"), report = Environment.GetEnvironmentVariable("NANO_SLANET_REPORT");
        if (string.IsNullOrEmpty(dir) || string.IsNullOrEmpty(report)) throw Xunit.Sdk.SkipException.ForSkip("NANO_SLANET_EXTRA / NANO_SLANET_REPORT not set");
        string? traces = Environment.GetEnvironmentVariable("NANO_SLANET_TRACES");
        string models = TestData.RequireModels();
        var lines = new System.Collections.Concurrent.ConcurrentDictionary<string, string>();
        var files = Directory.GetFiles(dir, "*.json").Order(StringComparer.Ordinal).ToList();
        Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = 2 }, file =>
        {
            string doc = Path.GetFileNameWithoutExtension(file);
            JsonElement f = JsonDocument.Parse(File.ReadAllText(file)).RootElement;
            var sb = new System.Text.StringBuilder();
            try
            {
                ModelProvider provider = traces is not null && Directory.Exists(Path.Combine(traces, doc)) ? new SlaNetReplay(doc, models, traces) : new ModelProvider();
                var conv = new Converter(models, new NanoOcrOptions { Threads = 1, Reference = true, SlaNet = true, SlaNetModel = ModelPath(), SidewaysFallback = false, Provider = provider });
                var pages = conv.Convert(f.GetProperty("source").GetString()!).ToList();
                var wp = f.GetProperty("pages").EnumerateArray().ToList();
                for (int i = 0; i < System.Math.Min(wp.Count, pages.Count); i++)
                {
                    string want = wp[i].GetProperty("frame_html").GetString()!, got = pages[i].Page.Html;
                    var wt = System.Text.RegularExpressions.Regex.Matches(want, "<table.*?</table>", System.Text.RegularExpressions.RegexOptions.Singleline).Select(m => m.Value).ToList();
                    var gt = System.Text.RegularExpressions.Regex.Matches(got, "<table.*?</table>", System.Text.RegularExpressions.RegexOptions.Singleline).Select(m => m.Value).ToList();
                    int same = wt.Zip(gt).Count(p => p.First == p.Second);
                    string mode = provider is SlaNetReplay ? "replay" : "interp";
                    sb.Append($"{(want == got ? "PAGE-OK" : "PAGE-DIFF")}\t{mode}\ttables {same}/{wt.Count} identical (C# {gt.Count})\t{doc} p{i}\n");
                    foreach (var (a, b) in wt.Zip(gt).Where(p => p.First != p.Second))
                        sb.Append($"    prototype {a[..System.Math.Min(a.Length, 300)]}\n    C#        {b[..System.Math.Min(b.Length, 300)]}\n");
                }
            }
            catch (Exception e)
            {
                sb.Append($"ERROR\t{doc}: {e.GetType().Name}: {e.Message}\n");
            }

            lines[doc] = sb.ToString();
        });
        File.WriteAllText(report, string.Concat(files.Select(f => lines[Path.GetFileNameWithoutExtension(f)])));
    }
}
