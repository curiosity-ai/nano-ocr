using System.Text.Json;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// End-to-end parity (the acceptance test of the port): every document of tests/data converted by the C#
/// <see cref="Converter"/> against Python's final output (tests/fixtures/trace/&lt;doc&gt;/pages.json, written by
/// tools/reference/trace_models.py): each page's HTML byte for byte, and its page JSON (export.page_json) value for value,
/// numbers compared as Python wrote them.
/// <para><b>Replay</b>: the models serve onnxruntime's recorded outputs and every feed is checked, so the orchestration is
/// proven independently of the interpreter. <b>Interpreter</b>: the same with this library's own ONNX interpreter.</para>
/// </summary>
public sealed class PipelineParityTests
{
    public static TheoryData<string> Documents()
    {
        var d = new TheoryData<string>();
        foreach (string doc in new[]
                 {
                     "arxiv_math", "digital", "multipage_g4", "page_chinese", "page_math", "page_rotated", "page_skewed",
                     "page_two_column", "scanned", "synth_arabic", "synth_cyrillic_greek", "synth_formula", "synth_hindi",
                     "synth_korean", "synth_table",
                 })
            d.Add(doc);
        return d;
    }

    internal static string DocumentPath(string doc)
    {
        string dir = TestData.Documents ?? throw Xunit.Sdk.SkipException.ForSkip("tests/data not found");
        string? f = Directory.EnumerateFiles(dir).FirstOrDefault(p => Path.GetFileNameWithoutExtension(p) == doc);
        return f ?? throw Xunit.Sdk.SkipException.ForSkip($"document {doc} not found");
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void Replay(string doc)
    {
        string models = TestData.RequireModels();
        var replay = new ReplayModels(doc, models);
        var diffs = Compare(doc, new Converter(models, 1, replay));
        // glyphtree's neighbour slots: Python's NumPy fallback breaks distance ties with np.argpartition (CPU-dependent),
        // the port toward the lower index, as native/gtnb.c does (see MathTests.MathReaderMatchesPipelineTrace)
        bool Tie(string m) => m.StartsWith("glyphtree", StringComparison.Ordinal) && (m.Contains(") nb: ") || m.Contains(") ef: "));
        var other = replay.Mismatches.Where(m => !Tie(m)).ToList();
        TestContext.Current.TestOutputHelper?.WriteLine($"{doc}: {replay.Mismatches.Count - other.Count} tie-dependent glyphtree feed differences");
        Assert.True(other.Count == 0, "feeds differ from Python's:\n" + string.Join("\n", other.Take(30)));
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(30)));
        replay.Mismatches.RemoveAll(Tie);
        replay.AssertAllConsumed();
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void Interpreter(string doc)
    {
        string models = TestData.RequireModels();
        TestData.RequireFixture(Path.Combine("trace", doc, "pages.json"));
        var diffs = Compare(doc, new Converter(models, 0, new ModelProvider()), confTolerance: 1e-4);
        // a line confidence is a mean of model probabilities, written rounded to 4 places: interpreter float noise can move
        // it across a rounding boundary (multipage_g4 line 24: Python 0.98405918, the interpreter 0.98404692 -> 0.9841 / 0.984)
        foreach (string n in diffs.Where(d => d.StartsWith("note:", StringComparison.Ordinal)))
            TestContext.Current.TestOutputHelper?.WriteLine(n);
        diffs.RemoveAll(d => d.StartsWith("note:", StringComparison.Ordinal));
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(30)));
    }

    internal static List<string> Compare(string doc, Converter conv, double confTolerance = 0, string traceRoot = "trace")
    {
        string path = DocumentPath(doc);
        using JsonDocument want = JsonDocument.Parse(File.ReadAllText(TestData.RequireFixture(Path.Combine(traceRoot, doc, "pages.json"))));
        var pages = conv.Convert(path).ToList();
        var diffs = new List<string>();
        var wp = want.RootElement.EnumerateArray().ToList();
        if (wp.Count != pages.Count) diffs.Add($"{doc}: {pages.Count} pages, Python {wp.Count}");
        for (int k = 0; k < System.Math.Min(wp.Count, pages.Count); k++)
        {
            var (index, page) = pages[k];
            string html = wp[k].GetProperty("html").GetString()!;
            if (page.Html != html) diffs.Add($"{doc} p{index} html differs:\n{FirstDiff(page.Html, html)}");
            using JsonDocument got = JsonDocument.Parse(PyJson.Dumps(Export.PageJson(page, index), 1));
            JsonDiff($"{doc} p{index} json", got.RootElement, wp[k].GetProperty("json"), diffs, confTolerance);
        }

        return diffs;
    }

    private static string FirstDiff(string a, string b)
    {
        int i = 0;
        while (i < a.Length && i < b.Length && a[i] == b[i]) i++;
        int s = System.Math.Max(0, i - 120);
        return $"  C#     ...{a[s..System.Math.Min(a.Length, i + 200)]}\n  Python ...{b[s..System.Math.Min(b.Length, i + 200)]}";
    }

    internal static void JsonDiff(string at, JsonElement got, JsonElement want, List<string> diffs, double confTolerance = 0)
    {
        if (diffs.Count > 60) return;
        if (got.ValueKind != want.ValueKind)
        {
            diffs.Add($"{at}: {got.GetRawText()} vs Python {want.GetRawText()}");
            return;
        }

        switch (want.ValueKind)
        {
            case JsonValueKind.Object:
            {
                var gk = got.EnumerateObject().Select(p => p.Name).ToList();
                var wk = want.EnumerateObject().Select(p => p.Name).ToList();
                if (!gk.SequenceEqual(wk)) diffs.Add($"{at}: keys [{string.Join(",", gk)}] vs Python [{string.Join(",", wk)}]");
                foreach (JsonProperty p in want.EnumerateObject())
                    if (got.TryGetProperty(p.Name, out JsonElement g)) JsonDiff($"{at}.{p.Name}", g, p.Value, diffs, confTolerance);
                break;
            }

            case JsonValueKind.Array:
            {
                int n = got.GetArrayLength(), m = want.GetArrayLength();
                if (n != m) diffs.Add($"{at}: {n} items vs Python {m}");
                for (int i = 0; i < System.Math.Min(n, m); i++) JsonDiff($"{at}[{i}]", got[i], want[i], diffs, confTolerance);
                break;
            }

            case JsonValueKind.String:
                if (got.GetString() != want.GetString()) diffs.Add($"{at}: \"{Trunc(got.GetString())}\" vs Python \"{Trunc(want.GetString())}\"");
                break;
            default:
                if (got.GetRawText() == want.GetRawText()) break;
                bool conf = at.EndsWith(".conf", StringComparison.Ordinal) && want.ValueKind == JsonValueKind.Number
                            && System.Math.Abs(got.GetDouble() - want.GetDouble()) <= confTolerance + 1e-12;
                diffs.Add($"{(conf ? "note: " : "")}{at}: {got.GetRawText()} vs Python {want.GetRawText()}");
                break;
        }
    }

    private static string Trunc(string? s) => s is null ? "null" : s.Length > 300 ? s[..300] + "..." : s;
}
