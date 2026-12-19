using NanoOcr.Routing;
using NanoOcr.Tables;

namespace NanoOcr.Tests;

/// <summary>
/// The table-quality signals (<see cref="NanoOcrOptions.TableQuality"/>) and the escalation model
/// (<see cref="TableEscalation"/>): the HTML shape on hand-made tables, and on the corpus that recording the signals changes
/// no output while every table gets its evidence and a risk.
/// </summary>
public sealed class TableQualityTests
{
    [Fact]
    public void ShapeOfPlainTable()
    {
        var s = TableShapeInfo.Of("<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td> </td></tr></table>");
        Assert.Equal(new TableShapeInfo(2, 2, 4, 0.25, 0, 0), s);
    }

    [Fact]
    public void ShapeWithSpans()
    {
        // a header spanning two columns, a cell spanning two rows: a full 3 x 3 grid, nothing ragged
        const string h = "<table><tr><td colspan=\"2\">h</td><td>x</td></tr>"
                         + "<tr><td rowspan=\"2\">r</td><td>1</td><td>2</td></tr><tr><td>3</td><td>4</td></tr></table>";
        var s = TableShapeInfo.Of(h);
        Assert.Equal(3, s.Rows);
        Assert.Equal(3, s.Columns);
        Assert.Equal(7, s.Cells);
        Assert.Equal(2, s.SpanCells);
        Assert.Equal(0, s.RaggedShare);
        Assert.Equal(0, s.EmptyShare);
    }

    [Fact]
    public void ShapeRagged()
    {
        var s = TableShapeInfo.Of("<table><tr><td>a</td><td>b</td><td>c</td></tr><tr><td>d</td></tr></table>");
        Assert.Equal(3, s.Columns);
        Assert.Equal(0.5, s.RaggedShare);
        Assert.Equal(TableShapeInfo.None, TableShapeInfo.Of(null));
        Assert.Equal(TableShapeInfo.None, TableShapeInfo.Of("<p>no table</p>"));
    }

    [Fact]
    public void FeatureNamesMatchFeatures()
    {
        Assert.Equal(TableEscalation.FeatureNames.Count, TableEscalation.Features(new TableEvidence()).Length);
        var page = new Page { Width = 100, Height = 100, Segs = [], Blocks = [], Source = "ocr" };
        Assert.Equal(TableEscalation.PageFeatureNames.Count, TableEscalation.PageFeatures(page).Length);
        Assert.Empty(TableEscalation.Tables(page));
        Assert.False(TableEscalation.Decide(page).Escalate);
    }

    /// <summary>
    /// Recording the signals changes nothing: every corpus document with a table reads to the same HTML, JSON and
    /// markdown with <see cref="NanoOcrOptions.TableQuality"/> on as off (SLANet on in both, as routing recommends for
    /// tables); with it on every table block carries its evidence, consistent with its HTML, and a risk in [0, 1] that is
    /// the product of the model's two probabilities, and a page with tables has no missed-table risk.
    /// </summary>
    [Theory]
    [InlineData("synth_table.png")]
    [InlineData("digital.pdf")]
    [InlineData("scanned.pdf")]
    [InlineData("page_two_column.png")]
    public void CorpusSignals(string doc)
    {
        string models = TestData.RequireModels();
        string path = TestData.RequireDocument(doc);
        string slanet = SlaNetTests.ModelPath();
        var off = new NanoOCR(new NanoOcrOptions { ModelDir = models, Threads = 4, SlaNet = true, SlaNetModel = slanet }).Convert(path).ToList();
        var on = new NanoOCR(new NanoOcrOptions { ModelDir = models, Threads = 4, SlaNet = true, SlaNetModel = slanet, TableQuality = true })
            .Convert(path).ToList();
        Assert.Equal(off.Count, on.Count);
        var log = TestContext.Current.TestOutputHelper;
        int tables = 0;
        for (int i = 0; i < on.Count; i++)
        {
            Assert.Equal(off[i].Html, on[i].Html);
            Assert.Equal(off[i].Json, on[i].Json);
            Assert.Equal(off[i].Markdown, on[i].Markdown);
            Assert.All(off[i].Page.Blocks, b => Assert.Null(b.TableEvidence));
            Assert.Null(off[i].Page.TableEvidence);
            Page page = on[i].Page;
            Assert.NotNull(page.TableEvidence);
            IReadOnlyList<TableQuality> q = TableEscalation.Tables(page);
            Assert.Equal(page.Blocks.Count(b => b.Label == "table" && !string.IsNullOrEmpty(b.Html)), q.Count);
            Assert.Equal(q.Count, page.TableEvidence!.TableBlocks);
            foreach (TableQuality t in q)
            {
                TableEvidence e = t.Evidence;
                Assert.Equal(TableShapeInfo.Of(t.Html), e.Final);
                Assert.True(e.NanoOcr.Rows > 0 && e.Lines > 0 && e.Words > 0 && e.AreaShare is > 0 and <= 1, $"{doc}: evidence {e.NanoOcr} {e.Lines} {e.AreaShare}");
                Assert.True(e.SlaNetRead, "SLANet reads every table block");
                Assert.True(e.LayoutTable is >= 0 and <= 1 && e.CellAmbiguity is >= 0 and <= 1 && e.SlaNetScore is > 0 and <= 1);
                if (e.SlaNetReplaced) Assert.Equal(e.SlaNet, e.Final);
                else Assert.Equal(e.NanoOcr, e.Final);
                Assert.All(TableEscalation.Features(e), v => Assert.True(double.IsFinite(v)));
                Assert.InRange(t.Risk, 0, 1);
                Assert.Equal(t.Real * t.Wrong, t.Risk, 12);
                Assert.Equal(TableEscalation.Risk(e), t.Risk, 12);
                log?.WriteLine($"{doc} p{on[i].Index} block {t.Block}: {e.Final.Rows}x{e.Final.Columns}, empty {e.Final.EmptyShare:0.00}, " +
                               $"spans {e.Final.SpanCells}, area {e.AreaShare:0.000}, real {t.Real:0.000} wrong {t.Wrong:0.000} risk {t.Risk:0.000}");
                tables++;
            }

            if (q.Count > 0) Assert.Equal(0, TableEscalation.MissedTableRisk(page));
            TableEscalationDecision d = TableEscalation.Decide(page);
            Assert.Equal(q.Any(t => t.Risk >= TableEscalationOptions.Default.Threshold) || d.MissedTableRisk >= TableEscalationOptions.Default.MissedTableThreshold, d.Escalate);

            // routing: a page the table keeps with NanoOCR goes to PaddleOCR-VL exactly when the decision escalates it
            var routed = new RoutedPage(on[i], PageClassifier.Classify(on[i]));
            EngineRecommendation plain = PageRouting.Recommend(routed.Category);
            Assert.Equal(plain.Engine == OcrEngine.NanoOcr && d.Escalate ? OcrEngine.PaddleOcrVL : plain.Engine,
                PageRouting.Recommend(routed, TableEscalationOptions.Default).Engine);
            var always = new TableEscalationOptions { Threshold = 0, MissedTableThreshold = 2 };
            Assert.Equal(q.Count > 0, TableEscalation.Decide(on[i], always).Escalate);
            Assert.Equal(q.Count, TableEscalation.Decide(on[i], always).Regions.Count);
        }

        if (doc != "page_two_column.png") Assert.True(tables > 0, $"{doc}: no table");
    }
}
