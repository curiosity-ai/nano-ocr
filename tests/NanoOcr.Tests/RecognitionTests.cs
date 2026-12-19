using System.Text.Json;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>Tests that change process-wide lexicon state run on their own.</summary>
[CollectionDefinition(nameof(LexiconStateCollection), DisableParallelization = true)]
public sealed class LexiconStateCollection;

/// <summary>
/// The recognition area (recognize.py, route.py, lexicon.py, labels.py, charlm.py, hangul.py, scriptfix.py) against
/// Python: every <c>RoutedRecognizer.__call__</c> the pipeline made on the corpus (tools/reference/
/// dump_recognition.py) is replayed with the very same crops, the recognizer models served from onnxruntime's
/// recorded runs (<see cref="ReplayModels"/>, which also checks every feed: the batches, widths and styles), and the
/// readings, sources, alternates and page score must equal Python's.
/// </summary>
[Collection(nameof(LexiconStateCollection))]
public class RecognitionTests : IDisposable
{
    // Loading the L lexicon sets lexicon._cyrillic_greek process-wide, as in Python; these tests run alone and put it back
    private readonly bool _cyrillicGreek = Lexicon.CyrillicGreek;

    public void Dispose()
    {
        Lexicon.CyrillicGreek = _cyrillicGreek;
        GC.SuppressFinalize(this);
    }

    public static TheoryData<string> Documents() =>
        new(TestData.Fixtures is { } f && Directory.Exists(Path.Combine(f, "recognition"))
            ? Directory.GetDirectories(Path.Combine(f, "recognition")).Where(d => File.Exists(Path.Combine(d, "calls.json"))).Select(Path.GetFileName).Order()!
            : ["page_two_column"]);

    /// <summary>A provider over the replay that answers <see cref="IModelSession.InputNames"/> from the model file.</summary>
    private sealed class NamedReplay(ReplayModels replay) : ModelProvider
    {
        /// <summary>Runs made, per model file.</summary>
        public Dictionary<string, int> Runs { get; } = [];

        public override bool Exists(string path) => replay.Exists(path);

        protected override IModelSession OpenFile(string path) => new Named(this, replay.Open(path), path);

        private sealed class Named(NamedReplay owner, IModelSession inner, string path) : IModelSession
        {
            private readonly string[] _inputs = [.. OnnxModel.Load(path).Graph.Inputs.Select(i => i.Name)];
            public string Name => inner.Name;
            public IReadOnlyList<string> InputNames => _inputs;
            public IReadOnlyList<string> OutputNames => inner.OutputNames;

            public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds)
            {
                owner.Runs[inner.Name] = owner.Runs.GetValueOrDefault(inner.Name) + 1;
                return inner.Run(outputs, feeds);
            }
        }
    }

    private static bool IsRecognitionModel(string m) => m.StartsWith("router", StringComparison.Ordinal) || m.StartsWith("rec_", StringComparison.Ordinal);

    /// <summary>A hi / tall crop Python never cut: asking for it is a divergence.</summary>
    private sealed class NotCut(List<string> log, string what) : IHiCrop
    {
        public InkCrop Get()
        {
            log.Add($"{what} was not cut in Python");
            return new InkCrop(8, 48, new float[8 * 48]);
        }
    }

    private static InkCrop Crop(Tensor t) => new(t.Shape[1], t.Shape[0], t.Floats.ToArray());

    private static List<IHiCrop>? HiList(JsonElement call, string key, Dictionary<string, Tensor> arrays, List<string> log, int callNo)
    {
        if (call.GetProperty(key).ValueKind == JsonValueKind.Null) return null;
        int n = call.GetProperty(key).GetInt32();
        var l = new List<IHiCrop>(n);
        for (int i = 0; i < n; i++)
            l.Add(arrays.TryGetValue($"{key}.{i}", out Tensor? t) ? Crop(t) : new NotCut(log, $"call {callNo} {key}[{i}]"));
        return l;
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void RoutedRecognizerMatchesPython(string document)
    {
        string models = TestData.RequireModels();
        string dir = TestData.RequireFixture(Path.Combine("recognition", document));
        var replay = new ReplayModels(document, models) { FloatTolerance = 0 };
        var provider = new NamedReplay(replay);
        var rr = new RoutedRecognizer(provider, models);
        using var serial = Core.Parallelism.Use(1);   // the replay serves recorded runs in Python's order
        Assert.True(Lexicon.CyrillicGreek);
        Assert.Equal(48, rr.Hi);
        using JsonDocument calls = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "calls.json")));
        var diffs = new List<string>();
        int lines = 0, exact = 0, callNo = 0;
        double worstConf = 0, worstX = 0;
        foreach (JsonElement call in calls.RootElement.EnumerateArray())
        {
            var arrays = Npz.Load(Path.Combine(dir, $"call_{callNo:0000}.npz"));
            int n = call.GetProperty("n").GetInt32();
            var crops = Enumerable.Range(0, n).Select(i => Crop(arrays[$"crop.{i}"])).ToList();
            var hi = HiList(call, "hi", arrays, diffs, callNo);
            rr.Tall = HiList(call, "tall", arrays, diffs, callNo);
            var got = rr.Read(crops, hi);
            rr.Tall = null;
            var want = call.GetProperty("out").EnumerateArray().ToList();
            var src = call.GetProperty("src").EnumerateArray().Select(e => e.GetString()).ToList();
            Assert.Equal(n, got.Count);
            for (int k = 0; k < n; k++)
            {
                lines++;
                string wt = want[k][0].GetString()!;
                double wc = want[k][1].GetDouble();
                double[] wx = [.. want[k][2].EnumerateArray().Select(e => e.GetDouble())];
                bool ok = got[k].Text == wt && got[k].Xs.Count == wx.Length && rr.LastSrc[k] == src[k];
                worstConf = Math.Max(worstConf, Math.Abs(got[k].Conf - wc));
                for (int q = 0; ok && q < wx.Length; q++) worstX = Math.Max(worstX, Math.Abs(got[k].Xs[q] - wx[q]));
                ok &= Math.Abs(got[k].Conf - wc) <= 1e-9 && (wx.Length == 0 || got[k].Xs.Zip(wx).All(p => Math.Abs(p.First - p.Second) <= 1e-9));
                if (ok) exact++;
                else
                    diffs.Add($"call {callNo} line {k}: '{got[k].Text}' {got[k].Conf} [{rr.LastSrc[k]}] vs Python '{wt}' {wc} [{src[k]}]");
            }

            var alt = call.GetProperty("alt").EnumerateObject().ToDictionary(p => int.Parse(p.Name), p => p.Value);
            if (alt.Count != rr.LastAlt.Count || alt.Any(kv => !rr.LastAlt.TryGetValue(kv.Key, out var a) || a.Text != kv.Value[0].GetString()
                    || Math.Abs(a.Conf - kv.Value[1].GetDouble()) > 1e-9))
                diffs.Add($"call {callNo}: last_alt {string.Join(",", rr.LastAlt.Keys)} vs Python {string.Join(",", alt.Keys)}");
            if (call.GetProperty("hwp").ValueKind != JsonValueKind.Null || rr.LastHwp is not null)
                diffs.Add($"call {callNo}: last_hwp {rr.LastHwp} vs Python {call.GetProperty("hwp")}");
            callNo++;
        }

        TestContext.Current.TestOutputHelper!.WriteLine($"{document}: {callNo} calls, {lines} lines, {exact} exact; worst |conf| {worstConf:g3}, |x| {worstX:g3}; " +
            $"max feed error {string.Join(", ", replay.MaxFeedError.Select(kv => $"{kv.Key} {kv.Value:g3}"))}");
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(40)));
        Assert.True(replay.Mismatches.Count == 0, "feeds differ from Python's:\n" + string.Join("\n", replay.Mismatches.Take(40)));
        using JsonDocument index = JsonDocument.Parse(File.ReadAllText(Path.Combine(TestData.RequireFixture(Path.Combine("trace", document)), "index.json")));
        var recorded = index.RootElement.EnumerateArray().Select(e => e.GetProperty("model").GetString()!).Where(IsRecognitionModel)
            .GroupBy(m => m).ToDictionary(g => g.Key, g => g.Count());
        Assert.Equal(recorded.OrderBy(kv => kv.Key), provider.Runs.OrderBy(kv => kv.Key));
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void LineGeometryMatchesPython(string document)
    {
        string models = TestData.RequireModels();
        string dir = TestData.RequireFixture(Path.Combine("recognition", document));
        var rec = new Recognizer(new ModelProvider(), Path.Combine(models, "rec.onnx"), Path.Combine(models, "meta.json"));
        using JsonDocument geo = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "geometry.json")));
        foreach (JsonElement g in geo.RootElement.EnumerateArray())
        {
            float[] c = [.. g.GetProperty("centre").EnumerateArray().Select(e => (float)e.GetDouble())];
            var (c2, h2) = rec.LineGeometry(c, g.GetProperty("H").GetDouble());
            Assert.Equal(g.GetProperty("out").EnumerateArray().Select(e => (float)e.GetDouble()), c2);
            Assert.Equal(g.GetProperty("H2").GetDouble(), h2);
        }
    }

    [Fact]
    public void LexiconProbesMatchPython()
    {
        string models = TestData.RequireModels();
        string file = TestData.RequireFixture(Path.Combine("recognition", "words.json"));
        var rr = new RoutedRecognizer(new ModelProvider(), models);
        Lexicon l = rr.Main.Lex!, w = rr.Recs["W_wina"].Lex!;
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(file));
        var bad = new List<string>();
        int n = 0;
        foreach (JsonElement p in doc.RootElement.EnumerateArray())
        {
            n++;
            string s = p.GetProperty("s").GetString()!;
            void Check(string what, bool got)
            {
                if (got != p.GetProperty(what).GetBoolean()) bad.Add($"{what}('{s}') = {got}");
            }

            if (PyText.Lower(s) != p.GetProperty("lower").GetString()) bad.Add($"lower('{s}') = '{PyText.Lower(s)}'");
            Check("inL", l.Set.Contains(s));
            Check("inLc", l.Common.Contains(s));
            Check("preL", l.IsPrefix(s));
            Check("inW", w.Set.Contains(s));
            Check("preW", w.IsPrefix(s));
            Check("suspL", l.Suspicious(s));
            Check("suspW", w.Suspicious(s));
            Check("needL", l.LineNeeds(s));
            Check("needW", w.LineNeeds(s));
        }

        Assert.True(bad.Count == 0, $"{bad.Count} of {n} probes differ:\n" + string.Join("\n", bad.Take(40)));
        Assert.Equal(609032, l.Set.Count);
        Assert.Equal(359032, l.Common.Count);
        Assert.Equal(729378, w.Set.Count);
    }

    [Fact]
    public void LowerMatchesPython()
    {
        string file = TestData.RequireFixture(Path.Combine("recognition", "lower.json"));
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(file));
        var lowered = doc.RootElement.EnumerateObject().ToDictionary(p => int.Parse(p.Name), p => p.Value.GetString()!);
        var bad = new List<string>();
        for (int c = 0; c < 0x110000; c++)
        {
            if (c is >= 0xD800 and <= 0xDFFF) continue;
            string s = PyText.Chr(c);
            string want = lowered.GetValueOrDefault(c, s);
            if (PyText.Lower(s) != want) bad.Add($"U+{c:X4}: '{PyText.Lower(s)}' vs '{want}'");
        }

        Assert.True(bad.Count == 0, $"{bad.Count} code points differ:\n" + string.Join("\n", bad.Take(40)));
    }

    [Fact]
    public void Log1pMatchesGlibc()
    {
        string file = TestData.RequireFixture(Path.Combine("recognition", "log1p.npz"));
        var z = Npz.Load(file);
        long[] x = z["x"].ToLongArray(), y = z["y"].ToLongArray();
        int bad = 0;
        string first = "";
        for (int i = 0; i < x.Length; i++)
        {
            double xv = BitConverter.Int64BitsToDouble(x[i]), got = PyMath.Log1p(xv);
            if (BitConverter.DoubleToInt64Bits(got) != y[i])
            {
                if (bad++ == 0) first = $"log1p({xv:R}) = {got:R}, Python {BitConverter.Int64BitsToDouble(y[i]):R}";
            }
        }

        Assert.True(bad == 0, $"{bad} of {x.Length} differ; first: {first}");
    }

    [Fact]
    public void SequenceMatcherOpcodes()
    {
        // difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() for these, from CPython 3.12
        var sm = new SequenceMatcher(["a", "b", "c", "d", "x", "y"], ["a", "c", "d", "e", "y"]);
        Assert.Equal([("equal", 0, 1, 0, 1), ("delete", 1, 2, 1, 1), ("equal", 2, 4, 1, 3), ("replace", 4, 5, 3, 4), ("equal", 5, 6, 4, 5)],
            sm.GetOpcodes());
        sm = new SequenceMatcher("the cat sat on the mat at home".Split(' '), "the cat sat at the mat on home today".Split(' '));
        Assert.Equal([("equal", 0, 3, 0, 3), ("replace", 3, 4, 3, 4), ("equal", 4, 6, 4, 6), ("replace", 6, 7, 6, 7), ("equal", 7, 8, 7, 8),
            ("insert", 8, 8, 8, 9)], sm.GetOpcodes());
    }

    private static TopK Top(Tensor v, Tensor i) => new(v.Floats.ToArray(), i.ToLongArray(), v.Shape[0], v.Shape[1]);

    private static string Show(IEnumerable<string> s) => string.Join("|", s);

    [Fact]
    public void LexiconFixMatchesPython()
    {
        string models = TestData.RequireModels();
        string dir = TestData.RequireFixture(Path.Combine("recognition", "units"));
        var rr = new RoutedRecognizer(new ModelProvider(), models);
        var z = Npz.Load(Path.Combine(dir, "lexfix.npz"));
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "lexfix.json")));
        var bad = new List<string>();
        int k = 0, changed = 0;
        foreach (JsonElement c in doc.RootElement.EnumerateArray())
        {
            Lexicon lex = rr.Recs[c.GetProperty("lex").GetString()!].Lex!;
            var (labels, ch) = lex.Fix(z[$"blank.{k}"].Floats.ToArray(), Top(z[$"topv.{k}"], z[$"topi.{k}"]), c.GetProperty("n").GetInt32());
            var want = c.GetProperty("labels").EnumerateArray().Select(e => (e[0].GetInt32(), e[1].GetInt32())).ToList();
            if (ch) changed++;
            if (ch != c.GetProperty("changed").GetBoolean() || !labels.SequenceEqual(want))
                bad.Add($"case {k} ({c.GetProperty("model").GetString()}): changed {ch}, {labels.Count} labels vs {want.Count}");
            k++;
        }

        TestContext.Current.TestOutputHelper!.WriteLine($"{k} lexicon cases, {changed} rescored");
        Assert.True(bad.Count == 0, $"{bad.Count} of {k} differ:\n" + string.Join("\n", bad.Take(30)));
    }

    [Fact]
    public void CharLMAndHangulMatchPython()
    {
        string models = TestData.RequireModels();
        string dir = TestData.RequireFixture(Path.Combine("recognition", "units"));
        var rr = new RoutedRecognizer(new ModelProvider(), models);
        var z = Npz.Load(Path.Combine(dir, "clm.npz"));
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "clm.json")));
        var bad = new List<string>();
        int k = 0;
        foreach (JsonElement c in doc.RootElement.EnumerateArray())
        {
            Recognizer rec = rr.Recs[c.GetProperty("model").GetString() == "rec_topk_C.onnx" ? "C" : "C_k"];
            List<string> Strs(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetString()!)];
            List<double> Dbls(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetDouble())];
            List<int> Ints(JsonElement e) => [.. e.EnumerateArray().Select(x => x.GetInt32())];
            TopK top = Top(z[$"topv.{k}"], z[$"topi.{k}"]);
            var (s1, ch) = rec.Clm!.Fix(Strs(c.GetProperty("seq")), Dbls(c.GetProperty("cs")), Ints(c.GetProperty("fr")), top);
            if (Show(s1) != Show(Strs(c.GetProperty("clm"))) || ch != c.GetProperty("changed").GetBoolean())
                bad.Add($"case {k} clm: {Show(s1)} vs {Show(Strs(c.GetProperty("clm")))}");
            var (s2, cs2, xs2, fr2) = rec.Hg!.Fix(s1, Dbls(c.GetProperty("cs")), Dbls(c.GetProperty("xs")), Ints(c.GetProperty("fr")), top);
            JsonElement hg = c.GetProperty("hg");
            if (Show(s2) != Show(Strs(hg[0])) || !cs2.SequenceEqual(Dbls(hg[1])) || !xs2.SequenceEqual(Dbls(hg[2])) || !fr2.SequenceEqual(Ints(hg[3])))
                bad.Add($"case {k} hangul: {Show(s2)} vs {Show(Strs(hg[0]))}");
            var (text, txs) = Labels.FromClassesAligned(s2, xs2);
            if (text != c.GetProperty("text").GetString() || !txs.SequenceEqual(Dbls(c.GetProperty("txs"))))
                bad.Add($"case {k} from_classes_aligned: {text} vs {c.GetProperty("text").GetString()}");
            k++;
        }

        Assert.True(bad.Count == 0, $"{bad.Count} of {k} differ:\n" + string.Join("\n", bad.Take(30)));
    }

    [Fact]
    public void TextPassesMatchPython()
    {
        string models = TestData.RequireModels();
        string file = TestData.RequireFixture(Path.Combine("recognition", "units", "text.json"));
        var rr = new RoutedRecognizer(new ModelProvider(), models);
        WordList vocab = rr.Main.Lex!.Set;
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(file));
        var bad = new List<string>();
        int n = 0;
        foreach (JsonElement c in doc.RootElement.GetProperty("texts").EnumerateArray())
        {
            n++;
            string t = c.GetProperty("t").GetString()!, u = c.GetProperty("u").GetString()!;
            if (Route.LexHarm(t, u, vocab) != c.GetProperty("harm").GetInt32()) bad.Add($"_lex_harm('{t}', '{u}') = {Route.LexHarm(t, u, vocab)}");
            if (Route.LexHarm(t, t, vocab) != c.GetProperty("harm_self").GetInt32()) bad.Add($"_lex_harm('{t}', same)");
            if (ScriptFix.FixLine(t) != c.GetProperty("fix_line").GetString()) bad.Add($"fix_line('{t}') = '{ScriptFix.FixLine(t)}'");
            if (Route.HomoglyphFix(t) != c.GetProperty("homoglyph").GetString()) bad.Add($"_homoglyph('{t}') = '{Route.HomoglyphFix(t)}'");
        }

        foreach (JsonElement c in doc.RootElement.GetProperty("cedilla").EnumerateArray())
        {
            List<string> inp = [.. c.GetProperty("in").EnumerateArray().Select(e => e.GetString()!)];
            if (Show(ScriptFix.FixPageCedilla(inp)) != Show(c.GetProperty("out").EnumerateArray().Select(e => e.GetString()!)))
                bad.Add($"fix_page_cedilla({Show(inp)})");
        }

        foreach (JsonElement c in doc.RootElement.GetProperty("visual").EnumerateArray())
        {
            string t = c.GetProperty("t").GetString()!, v = Labels.ToVisual(t);
            if (v != c.GetProperty("visual").GetString()) bad.Add($"to_visual('{t}') = '{v}'");
            List<string> ch = [.. NanoOcr.Pipeline.Py.CodePoints(c.GetProperty("visual").GetString()!).Select(PyText.Chr)];
            List<double> xs = [.. Enumerable.Range(0, ch.Count).Select(i => i * 1.5)];
            var (lc, lx) = Labels.ToLogical(ch, xs);
            JsonElement wl = c.GetProperty("logical"), wa = c.GetProperty("aligned");
            if (Show(lc) != Show(wl[0].EnumerateArray().Select(e => e.GetString()!)) || !lx.SequenceEqual(wl[1].EnumerateArray().Select(e => e.GetDouble())))
                bad.Add($"to_logical('{v}')");
            var (fc, fx) = Labels.FromClassesAligned(lc, lx);
            if (fc != wa[0].GetString() || !fx.SequenceEqual(wa[1].EnumerateArray().Select(e => e.GetDouble())))
                bad.Add($"from_classes_aligned('{v}') = '{fc}' vs '{wa[0].GetString()}'");
        }

        Assert.True(bad.Count == 0, $"{bad.Count} differ ({n} texts):\n" + string.Join("\n", bad.Take(30)));
    }
}
