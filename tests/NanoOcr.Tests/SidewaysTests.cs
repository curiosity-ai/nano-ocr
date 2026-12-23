using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// The sideways fallback (<see cref="NanoOcrOptions.SidewaysFallback"/>): it leaves every corpus page exactly as Python reads
/// it — by replay, so a page that so much as probed a region would fail on a model run Python never made — and it reads the
/// quarter-turned table of tests/sideways/synth_sideways.png (tools/corpus/make_sideways.py), which the upright reading
/// turns into noise.
/// </summary>
public sealed class SidewaysTests
{
    public static TheoryData<string> Documents() => PipelineParityTests.ImageDocuments();

    [Theory]
    [MemberData(nameof(Documents))]
    public void CorpusUnchanged(string doc)
    {
        string models = TestData.RequireModels();
        var replay = new ReplayModels(doc, models);
        var conv = new Converter(models, new NanoOcrOptions { Provider = replay, Threads = 1, SidewaysFallback = true, Reference = true });
        var diffs = PipelineParityTests.Compare(doc, conv);
        bool Tie(string m) => m.StartsWith("glyphtree", StringComparison.Ordinal) && (m.Contains(") nb: ") || m.Contains(") ef: "));
        Assert.True(replay.Mismatches.All(Tie), "feeds differ from Python's:\n" + string.Join("\n", replay.Mismatches.Take(30)));
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(30)));
    }

    private static string Synthetic()
    {
        string dir = TestData.Documents ?? throw Xunit.Sdk.SkipException.ForSkip("tests/data not found");
        string f = Path.Combine(Path.GetDirectoryName(dir)!, "sideways", "synth_sideways.png");
        return File.Exists(f) ? f : throw Xunit.Sdk.SkipException.ForSkip("tests/sideways/synth_sideways.png not found");
    }

    [Fact]
    public void ReadsAQuarterTurnedTable()
    {
        string models = TestData.RequireModels();
        string path = Synthetic();
        var on = new NanoOCR(new NanoOcrOptions { ModelDir = models, Threads = 0, SidewaysFallback = true }).Convert(path).Single();
        var off = new NanoOCR(new NanoOcrOptions { ModelDir = models, Threads = 0, SidewaysFallback = false }).Convert(path).Single();

        // upright, the table is not read
        Assert.DoesNotContain("Aldermoor", off.Html, StringComparison.Ordinal);
        Assert.DoesNotContain(off.Page.Blocks, b => b.Label == "table");

        // with the fallback: the table, its caption and its note, in place between the paragraph and the footer
        Page p = on.Page;
        Assert.True(p.Timings.ContainsKey("sideways_q"));
        Block table = Assert.Single(p.Blocks, b => b.Label == "table" && b.Html is not null);
        foreach (string cell in new[] { "Site", "Spring yield", "Aldermoor", "Brackenridge", "Corran Vale", "Harlow End", "All sites", "+15%", "167" })
            Assert.Contains($">{cell}<", table.Html, StringComparison.Ordinal);
        string[] order = ["Okafor and Lindqvist", "Table 3 below summarises", "Table 3. Field trial results", "Aldermoor", "Yields are dry matter", "Journal of Applied Field Studies"];
        int at = -1;
        foreach (string s in order)
        {
            int k = on.Html.IndexOf(s, StringComparison.Ordinal);
            Assert.True(k > at, $"'{s}' out of order in\n{on.Html}");
            at = k;
        }

        // the upright noise the table was read as is gone, the table's lines run a quarter turn, the boxes are on the page
        Assert.All(p.Segs.Where(s => s.Text.Contains("Aldermoor")), s => Assert.Equal(3, s.Quarter));
        Assert.All(p.Segs, s => Assert.True(s.Box[0] >= 0 && s.Box[1] >= 0 && s.Box[2] <= p.Width && s.Box[3] <= p.Height));
        Assert.True(p.Segs.Count(s => s.Conf < 0.85) <= off.Page.Segs.Count(s => s.Conf < 0.85) - 3);
        Assert.Contains("<table", on.Markdown, StringComparison.Ordinal);
    }

    [Fact]
    public void NoRegionOnAReadPage()
    {
        string models = TestData.RequireModels();
        var conv = new Converter(models, new NanoOcrOptions { Provider = new ReplayModels("page_two_column", models), Threads = 1, Reference = true });
        var (_, page) = conv.Convert(PipelineParityTests.DocumentPath("page_two_column")).Single();
        Assert.Null(Converter.UnreadRegion(Imaging.ImageReader.ReadImage(PipelineParityTests.DocumentPath("page_two_column")), page.Segs));
    }
}
