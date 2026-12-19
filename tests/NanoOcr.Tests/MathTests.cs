using System.Text.Json;
using NanoOcr.Imaging;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// The math area (Math/) against Python on every corpus document that reaches it (tools/reference/dump_math.py writes
/// tests/fixtures/math/&lt;doc&gt;/calls.json): MathReader.read on the text-layer pages, MathV1.detect / read on the
/// scans, and the pipeline's math helpers. Models are replayed from the onnxruntime trace, so every feed is compared
/// with Python's (step by step through the formula decoder) and every result is computed from Python's model outputs.
/// Strings, ids, labels, boxes and confidences must be equal exactly.
/// </summary>
public class MathTests
{
    public static TheoryData<string> Documents() => ["arxiv_math", "digital", "page_math", "synth_formula", "synth_cyrillic_greek"];

    private static List<JsonElement> Calls(string doc, string fn)
    {
        string dir = TestData.RequireFixture(Path.Combine("math", doc));
        var all = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "calls.json"))).RootElement.EnumerateArray().ToList();
        return [.. all.Where(c => c.GetProperty("fn").GetString() == fn)];
    }

    private static readonly Dictionary<string, MathChars> CharsCache = [];

    private static MathChars LoadChars(string doc, int k) => LoadCharsIn(TestData.RequireFixture(Path.Combine("math", doc)), k);

    private static MathChars LoadCharsIn(string dir, int k)
    {
        string key = dir + "/" + k;
        lock (CharsCache)
        {
            if (CharsCache.TryGetValue(key, out var c)) return c;
            var z = Npz.Load(Path.Combine(dir, $"chars_{k}.npz"));
            using var j = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, $"chars_{k}.json")));
            var text = j.RootElement.GetProperty("text").EnumerateArray().Select(e => e.GetString()!).ToList();
            var font = j.RootElement.GetProperty("font").EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Null ? null : e.GetString()).ToList();
            int n = text.Count;
            c = new MathChars(text, font, [.. z["flags"].Longs[..z["flags"].Length].ToArray().Select(v => (int)v)],
                z["size"].Floats[..n].ToArray(), z["tight"].Floats[..(4 * n)].ToArray(), z["origin"].Floats[..(2 * n)].ToArray(),
                z["generated"].Bools[..n].ToArray(), z["invisible"].Bools[..n].ToArray());
            CharsCache[key] = c;
            return c;
        }
    }

    private static List<int> Ints(JsonElement e) => [.. e.EnumerateArray().Select(v => v.GetInt32())];

    private static List<MathForm> Forms(JsonElement e) =>
        [.. e.EnumerateArray().Select(f => new MathForm(Ints(f[0]), f[1].GetString()!))];

    private static string Show(IEnumerable<MathForm> forms) =>
        string.Join(" | ", forms.Select(f => $"[{string.Join(",", f.Members)}] {f.Latex}"));

    /// <summary>Every recorded run of <paramref name="model"/> was asked for (one more run must find none left).</summary>
    private static void AssertNoRunsLeft(ReplayModels replay, string model)
    {
        IModelSession s = replay.Open(Path.Combine(replay.ModelDir, model));
        var ex = Record.Exception(() => s.Run(["x"], new Dictionary<string, Tensor>()));
        Assert.True(ex is InvalidOperationException && ex.Message.Contains("Python made fewer runs"), $"{model}: recorded runs left over");
    }

    /// <summary>
    /// MathReader.read against Python run with glyphtree's neighbour ties broken toward the lower node index (what
    /// native/gtnb.c and this port do; <c>dump_math.py --gt-native</c>): every feed, every formula, every text id exact.
    /// </summary>
    [Theory]
    [MemberData(nameof(Documents))]
    public void MathReaderMatchesPython(string doc)
    {
        string dir = TestData.RequireFixture(Path.Combine("math", doc));
        if (!Directory.Exists(Path.Combine(dir, "gtnative"))) Assert.Skip($"{doc}: no text-layer math");
        var replay = CheckReader(doc, Path.Combine(dir, "gtnative"), Path.Combine("..", "math", doc, "gtnative"));
        Assert.True(replay.Mismatches.Count == 0, "feeds differ:\n" + string.Join("\n", replay.Mismatches.Take(20)));
    }

    /// <summary>
    /// MathReader.read against the pipeline trace, where Python's NumPy fallback chose among tied neighbour distances
    /// with np.argpartition (on this machine x86-simd-sort's AVX-512 argselect, so the choice is CPU-dependent): formulas
    /// and text ids must still be exact; feeds may differ only in the candidate slots (nb) and the edge features that
    /// follow them (ef).
    /// </summary>
    [Theory]
    [MemberData(nameof(Documents))]
    public void MathReaderMatchesPipelineTrace(string doc)
    {
        string dir = TestData.RequireFixture(Path.Combine("math", doc));
        if (Calls(doc, "MathReader.read").Count == 0) Assert.Skip($"{doc}: no text-layer math");
        var replay = CheckReader(doc, dir, doc);
        var other = replay.Mismatches.Where(m => !m.Contains(") nb: ") && !m.Contains(") ef: ")).ToList();
        Assert.True(other.Count == 0, "feeds differ:\n" + string.Join("\n", other.Take(20)));
        TestContext.Current.TestOutputHelper?.WriteLine($"{doc}: tie-dependent feed differences: {replay.Mismatches.Count}\n" +
            string.Join("\n", replay.Mismatches));
    }

    private static ReplayModels CheckReader(string doc, string callsDir, string traceDoc)
    {
        string models = TestData.RequireModels();
        var calls = JsonDocument.Parse(File.ReadAllText(Path.Combine(callsDir, "calls.json"))).RootElement.EnumerateArray()
            .Where(c => c.GetProperty("fn").GetString() == "MathReader.read").ToList();
        var replay = new ReplayModels(traceDoc, models);
        var reader = new MathReader(replay, Path.Combine(models, "glyphtree.onnx"), Path.Combine(models, "glyphtree.json"));
        var diffs = new List<string>();
        int k = 0, forms = 0;
        foreach (JsonElement c in calls)
        {
            MathChars chars = LoadCharsIn(callsDir, c.GetProperty("chars").GetInt32());
            List<int> ids = Ints(c.GetProperty("ids"));
            float[] rules = [.. c.GetProperty("rules").EnumerateArray().SelectMany(r => r.EnumerateArray().Select(v => (float)v.GetDouble()))];
            Assert.True(c.GetProperty("box32").GetBoolean());
            float[] box = [.. c.GetProperty("box").EnumerateArray().Select(v => (float)v.GetDouble())];
            var (got, text) = reader.Read(chars, ids, rules, box, c.GetProperty("force").GetBoolean(), c.GetProperty("page_mathy").GetBoolean());
            JsonElement o = c.GetProperty("out");
            List<MathForm> want = Forms(o.GetProperty("forms"));
            forms += want.Count;
            if (Show(got) != Show(want)) diffs.Add($"call {k}: C# {Show(got)}\n   Python {Show(want)}");
            if (!text.SequenceEqual(Ints(o.GetProperty("text")))) diffs.Add($"call {k}: text ids differ");
            k++;
        }

        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(20)));
        AssertNoRunsLeft(replay, "glyphtree_mt.onnx");
        TestContext.Current.TestOutputHelper?.WriteLine($"{doc}: {calls.Count} reads, {forms} formulas, max float feed error " +
            string.Join(", ", replay.MaxFeedError.Select(kv => $"{kv.Key} {kv.Value:g3}")));
        return replay;
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void MathV1MatchesPython(string doc)
    {
        string models = TestData.RequireModels();
        string dir = TestData.RequireFixture(Path.Combine("math", doc));
        var all = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "calls.json"))).RootElement.EnumerateArray()
            .Where(c => c.GetProperty("fn").GetString() is "MathV1.detect" or "MathV1.read").ToList();
        if (all.Count == 0) Assert.Skip($"{doc}: no scanned math");
        var replay = new ReplayModels(doc, models);
        var v1 = new MathV1(replay, models);
        var diffs = new List<string>();
        double worstConf = 0;
        foreach (JsonElement c in all)
        {
            var z = Npz.Load(Path.Combine(dir, $"arr_{c.GetProperty("arr").GetInt32()}.npz"));
            JsonElement o = c.GetProperty("out");
            if (c.GetProperty("fn").GetString() == "MathV1.detect")
            {
                GrayImage g = Gray(z["gray"]);
                double[] thr = [.. c.GetProperty("thr").EnumerateArray().Select(v => v.GetDouble())];
                List<FormulaBox> got = v1.Detect(g, thr[0], thr[1], c.GetProperty("nms").GetDouble());
                var want = o.EnumerateArray().Select(b => new FormulaBox(b[0].GetDouble(), b[1].GetDouble(), b[2].GetDouble(),
                    b[3].GetDouble(), b[4].GetDouble(), b[5].GetInt32())).ToList();
                if (!got.SequenceEqual(want))
                    diffs.Add($"detect: C# {string.Join("; ", got)}\n   Python {string.Join("; ", want)}");
            }
            else
            {
                GrayImage g = Gray(z["gray"]);
                GrayImage gin = Gray(z["ink_map_in"]);
                float[] ink = z["ink"].Floats[..z["ink"].Length].ToArray();
                MathV1Read r = v1.Read(g, x =>
                {
                    Assert.Equal(gin.Pixels, x.Pixels);
                    return ink;
                });
                string latex = o[0].GetString()!;
                double conf = o[1].GetDouble();
                List<string> toks = [.. o[2].EnumerateArray().Select(t => t.GetString()!)];
                worstConf = Math.Max(worstConf, Math.Abs(r.Conf - conf));
                if (r.Latex != latex || !r.Tokens.SequenceEqual(toks) || r.Conf != conf)
                    diffs.Add($"read: C# {r.Latex} ({r.Conf:R})\n   Python {latex} ({conf:R})");
            }
        }

        Assert.True(replay.Mismatches.Count == 0, "feeds differ:\n" + string.Join("\n", replay.Mismatches.Take(20)));
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(20)));
        foreach (string m in new[] { "formdet.onnx", "mathenc.onnx", "mathdec.onnx" })
            if (replay.Exists(Path.Combine(models, m)) && File.Exists(Path.Combine(TestData.RequireFixture(Path.Combine("trace", doc)), "index.json")))
                AssertNoRunsLeftIfRecorded(replay, doc, m);
        TestContext.Current.TestOutputHelper?.WriteLine($"{doc}: {all.Count} calls, max float feed error " +
            string.Join(", ", replay.MaxFeedError.Select(kv => $"{kv.Key} {kv.Value:g3}")));
    }

    private static void AssertNoRunsLeftIfRecorded(ReplayModels replay, string doc, string model)
    {
        string index = File.ReadAllText(Path.Combine(TestData.RequireFixture(Path.Combine("trace", doc)), "index.json"));
        if (index.Contains($"\"{model}\"", StringComparison.Ordinal)) AssertNoRunsLeft(replay, model);
    }

    private static GrayImage Gray(Tensor t)
    {
        var px = new byte[t.Length];
        ReadOnlySpan<long> l = t.Longs;
        for (int i = 0; i < px.Length; i++) px[i] = (byte)l[i];
        return new GrayImage(t.Shape[1], t.Shape[0], px);
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void PipelineMathHelpersMatchPython(string doc)
    {
        int n = 0;
        foreach (JsonElement c in Calls(doc, "_prose_form"))
        {
            MathChars chars = LoadChars(doc, c.GetProperty("chars").GetInt32());
            Assert.Equal(c.GetProperty("fnt").GetBoolean(), chars.HasFonts);
            JsonElement f = c.GetProperty("form");
            var form = new MathForm(Ints(f[0]), f[1].GetString()!);
            Assert.True(c.GetProperty("out").GetBoolean() == MathRules.ProseForm(form, chars, c.GetProperty("page_mathy").GetBoolean()),
                $"_prose_form {form}");
            n++;
        }

        foreach (JsonElement c in Calls(doc, "_apply_math"))
        {
            MathChars chars = LoadChars(doc, c.GetProperty("chars").GetInt32());
            var segs = new Dictionary<int, Seg>();
            int max = 0;
            foreach (JsonProperty p in c.GetProperty("segs").EnumerateObject())
            {
                int si = int.Parse(p.Name);
                max = Math.Max(max, si);
                segs[si] = new Seg
                {
                    Text = p.Value.GetProperty("text").GetString()!, Box = [0, 0, 0, 0], Size = 0,
                    Words = [.. p.Value.GetProperty("words").EnumerateArray().Select(w => new Word([0, 0, 0, 0], w.GetString()!))],
                    Chars = [.. p.Value.GetProperty("chars").EnumerateArray().Select(Ints)],
                };
            }

            var list = new Seg[max + 1];
            foreach (var (si, s) in segs) list[si] = s;
            var bl = new Block("text", Ints(c.GetProperty("bl_segs")), [0, 0, 0, 0]);
            MathRules.ApplyMath(list, bl, Forms(c.GetProperty("forms")), chars, c.GetProperty("display").GetBoolean());
            foreach (JsonProperty p in c.GetProperty("out").EnumerateObject())
                Assert.Equal(p.Value.GetString(), list[int.Parse(p.Name)].Text);
            n++;
        }

        foreach (JsonElement c in Calls(doc, "_inline_plain"))
        {
            Assert.Equal(c.GetProperty("out").GetBoolean(), MathRules.InlinePlain(c.GetProperty("args")[0].GetString()!));
            n++;
        }

        foreach (JsonElement c in Calls(doc, "_v1_math"))
        {
            Assert.Equal(c.GetProperty("out").GetBoolean(), MathV1.MathContent(c.GetProperty("args")[0].GetString()!));
            n++;
        }

        foreach (JsonElement c in Calls(doc, "_math_line"))
        {
            Assert.Equal(c.GetProperty("out").GetBoolean(), MathRules.MathLine(c.GetProperty("args")[0].GetString()!));
            n++;
        }

        foreach (JsonElement c in Calls(doc, "_inl_feats"))
        {
            JsonElement a = c.GetProperty("args");
            double? size = a.GetProperty("sg_size").ValueKind == JsonValueKind.Null ? null : a.GetProperty("sg_size").GetDouble();
            double[] got = MathRules.InlFeats(a.GetProperty("sc").GetDouble(), a.GetProperty("conf").GetDouble(), a.GetProperty("latex").GetString(),
                [.. a.GetProperty("covered").EnumerateArray().Select(e => e.GetString()!)], [.. a.GetProperty("core").EnumerateArray().Select(e => e.GetString()!)],
                a.GetProperty("lexall").GetBoolean(), a.GetProperty("sg_conf").GetDouble(), a.GetProperty("sg_nwords").GetInt32(), size,
                Ints(a.GetProperty("idx")), a.GetProperty("n_box").GetInt32(), a.GetProperty("n_disp").GetInt32(), a.GetProperty("cues").GetInt32(),
                a.GetProperty("x0").GetDouble(), a.GetProperty("y0").GetDouble(), a.GetProperty("x1").GetDouble(), a.GetProperty("y1").GetDouble());
            double[] want = [.. c.GetProperty("out").EnumerateArray().Select(e => e.GetDouble())];
            Assert.Equal(want, got);
            n++;
        }

        var gateCalls = Calls(doc, "_inl_gate");
        if (gateCalls.Count > 0)
        {
            var gate = MathRules.InlGate.Load(Path.Combine(TestData.RequireModels(), "inl_gate.npz"));
            foreach (JsonElement c in gateCalls)
            {
                double got = gate.Score([.. c.GetProperty("args").EnumerateArray().Select(e => e.GetDouble())]);
                double want = c.GetProperty("out").GetDouble();
                Assert.True(Math.Abs(got - want) <= 1e-12, $"_inl_gate {got:R} vs {want:R}");
                Assert.Equal(want >= gate.Thr, got >= gate.Thr);
                n++;
            }
        }

        if (n == 0) Assert.Skip($"{doc}: no math helper calls");
    }

    [Fact]
    public void PureHelpersMatchPython()
    {
        string path = TestData.RequireFixture(Path.Combine("math", "pure.json"));
        using var d = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement r = d.RootElement;
        foreach (JsonElement e in r.GetProperty("inline_plain").EnumerateArray())
            Assert.True(e[1].GetBoolean() == MathRules.InlinePlain(e[0].GetString()!), $"_inline_plain {e[0]}");
        foreach (JsonElement e in r.GetProperty("math_content").EnumerateArray())
            Assert.True(e[1].GetBoolean() == MathV1.MathContent(e[0].GetString()!), $"math_content {e[0]}");
        foreach (JsonElement e in r.GetProperty("detokenize").EnumerateArray())
            Assert.Equal(e[1].GetString(), MathV1.Detokenize([.. e[0].EnumerateArray().Select(t => t.GetString()!)]));
        foreach (JsonElement e in r.GetProperty("math_line").EnumerateArray())
            Assert.True(e[1].GetBoolean() == MathRules.MathLine(e[0].GetString()!), $"_math_line {e[0]}");
        foreach (JsonElement e in r.GetProperty("font_bucket").EnumerateArray())
        {
            Assert.Equal(e[1].GetInt32(), GlyphTree.FontBucket(e[0].GetString()));
            Assert.Equal(e[2].GetString(), GlyphTree.FontFamily(e[0].GetString()));
        }

        foreach (JsonElement e in r.GetProperty("looks_math").EnumerateArray())
            Assert.True(e[3].GetBoolean() == MathRead.LooksMath(e[0].GetString()!, e[1].GetString(), e[2].GetBoolean()),
                $"looks_math({e[0]}, {e[1]}, {e[2]})");
        foreach (JsonElement e in r.GetProperty("is_tex_text_font").EnumerateArray())
            Assert.Equal(e[1].GetBoolean(), MathRead.IsTexTextFont(e[0].GetString()));
        var cmd = MathTree.LoadCmds(Path.Combine(TestData.RequireModels(), "math_cmds.json"));
        foreach (JsonElement e in r.GetProperty("latex_sym").EnumerateArray())
            Assert.Equal(e[2].GetString(), MathTree.LatexSym(e[0].GetString()!, e[1].GetInt32(), cmd));
        foreach (JsonElement e in r.GetProperty("join").EnumerateArray())
            Assert.Equal(e[1].GetString(), MathTree.Join([.. e[0].EnumerateArray().Select(t => t.GetString()!)]));
    }

    /// <summary>NumPy's float32 exp (the detector's sigmoid) and Pillow's bilinear resize, bit for bit.</summary>
    [Fact]
    public void NumpyExpAndPillowResizeMatchPython()
    {
        var z = Npz.Load(TestData.RequireFixture(Path.Combine("math", "pure.npz")));
        ReadOnlySpan<float> xs = z["exp_x"].Floats, ys = z["exp_y"].Floats;
        int bad = 0;
        for (int i = 0; i < xs.Length; i++)
            if (BitConverter.SingleToInt32Bits(NpExp.Exp(xs[i])) != BitConverter.SingleToInt32Bits(ys[i])) bad++;
        Assert.Equal(0, bad);
        using var d = JsonDocument.Parse(File.ReadAllText(TestData.RequireFixture(Path.Combine("math", "pure.json"))));
        foreach (JsonElement e in d.RootElement.GetProperty("pil").EnumerateArray())
        {
            int k = e[0].GetInt32(), ow = e[1].GetInt32(), oh = e[2].GetInt32();
            GrayImage src = Gray(z[$"pil_in_{k}"]), want = Gray(z[$"pil_out_{k}"]);
            byte[] got = PilBilinear.Resize(src.Pixels, src.Width, src.Height, ow, oh);
            Assert.Equal(want.Pixels, got);
        }
    }
}
