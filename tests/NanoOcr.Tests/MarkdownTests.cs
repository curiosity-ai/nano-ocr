using System.Net;
using System.Text.RegularExpressions;
using NanoOcr.Markdown;

namespace NanoOcr.Tests;

/// <summary>
/// The PaddleOCR-style markdown (<see cref="MarkdownWriter"/>) and the document-level passes (<see cref="MarkdownDocument"/>,
/// <see cref="TitleLevels"/>, <see cref="TableMerger"/>), ported from PicoOCR's MarkdownTests, plus NanoOCR's block mapping
/// (<see cref="PageMarkdown"/>) and, on every corpus page, the check that the markdown says the same words as the HTML.
/// </summary>
public sealed partial class MarkdownTests
{
    private const string Td = "<td style='text-align: center; word-wrap: break-word;'>";
    private const string StyledTable = "<table border=1 style='margin: auto; word-wrap: break-word;'>";

    private static PageElement H(string text, float size = 20, float y = 0) =>
        new() { Label = "heading", Kind = ElementKind.Heading, Text = text, LineHeight = size, Box = [0, y, 300, y + size] };

    private static PageElement P(string text, string label = "text") =>
        new() { Label = label, Kind = ElementKind.Paragraph, Text = text, Furniture = label == "page_furniture", LineHeight = 10 };

    private static PageElement Li(string text) => new() { Label = "list", Kind = ElementKind.List, Items = [text], LineHeight = 10 };

    private static PageElement Cap(string text) => new() { Label = "caption", Kind = ElementKind.Caption, Text = text, LineHeight = 10 };

    private static PageElement Tab(float x0, float x1, params (string A, string B)[] rows) => new()
    {
        Label = "table", Kind = ElementKind.Table, Box = [x0, 100, x1, 200], LineHeight = 10,
        Table = new TableGrid(2, [.. rows.Select((r, i) => new GridRow([new GridCell(r.A), new GridCell(r.B)], i == 0))]),
    };

    private static string Row(params string[] cells) => "<tr>" + string.Concat(cells.Select(c => Td + c + "</td>")) + "</tr>";

    [Fact]
    public void PaddleStyleWritesWhatPaddleOcrWrites()
    {
        List<PageElement> page =
        [
            H("1. Introduction"),
            P("Optical character recognition turns pages."),
            Li("1. Detect."), Li("2. Read."),
            Cap("Table 1: Speed."),
            Tab(0, 160, ("Engine", "Pages/s"), ("Nano", "49"), ("Other", "3")),
            new() { Label = "equation", Kind = ElementKind.Equation, Text = "$$E=mc^{2}$$ (1)" },
            P("Page 1", "page_furniture"),
        ];

        string expected =
            "### 1. Introduction\n\n"
            + "Optical character recognition turns pages.\n\n"
            + "1. Detect.\n\n2. Read.\n\n"
            + "<div style=\"text-align: center;\">Table 1: Speed.</div>\n\n\n\n"
            + StyledTable + Row("Engine", "Pages/s") + Row("Nano", "49") + Row("Other", "3") + "</table>\n\n"
            + "$$E=mc^{2}$$ (1)";
        Assert.Equal(expected, MarkdownWriter.Write(page, MarkdownOptions.Default));
        Assert.Equal(expected + "\n\nPage 1", MarkdownWriter.Write(page, MarkdownOptions.Default, keepFurniture: true));

        // The plain variant: no styles, the caption as text, the table two lines down.
        Assert.Equal(
            "Table 1: Speed.\n\n\n\n<table><tr><td>Engine</td><td>Pages/s</td></tr><tr><td>Nano</td><td>49</td></tr><tr><td>Other</td><td>3</td></tr></table>",
            MarkdownWriter.Write(page.Skip(4).Take(2).ToList(), MarkdownOptions.Default with { Pretty = false }));
    }

    [Theory]
    [InlineData("1. Introduction", "### 1. Introduction")]
    [InlineData("2.Method", "### 2. Method")]
    [InlineData("1.2 Scope", "### 1.2 Scope")]
    [InlineData("1.2.3 Detail", "#### 1.2.3 Detail")]
    [InlineData("Results", "## Results")]
    [InlineData("（三）结果", "## （三） 结果")]
    public void HeadingDepthFollowsNumbering(string title, string expected) =>
        Assert.Equal(expected, MarkdownWriter.FormatTitle(title));

    [Fact]
    public void TitleLevelsVoteOnNumberingStyleAndSize()
    {
        int[] levels = TitleLevels.Levels(["1 Introduction", "1.1 Scope", "2 Method", "Abstract", "Appendix notes"], [30, 22, 31, 22, 22]);
        Assert.Equal([1, 2, 1, 1, 2], levels);

        // One type size measured a pixel apart is one level, not two.
        IReadOnlyDictionary<int, int> map = TitleLevels.ClusterHeights([20, 21, 20, 21]);
        Assert.Equal(1, map[20]);
        Assert.Equal(1, map[21]);
        map = TitleLevels.ClusterHeights([16, 24, 32]);
        Assert.Equal([3, 2, 1], new[] { map[16], map[24], map[32] });

        List<PageElement> page = [H("1 Introduction", 30), H("1.1 Scope", 22), P("Body.")];
        string md = MarkdownDocument.Finish([page], MarkdownOptions.Default with { TitleLevels = true, DocTitle = false })[0];
        Assert.Equal("## 1 Introduction\n\n### 1.1 Scope\n\nBody.", md);
    }

    [Fact]
    public void TheOpeningHeadingIsTheTitleOnlyWhenClearlyLargest()
    {
        List<PageElement> big = [H("Fast Line Recognition", 30), H("1. Introduction", 20, 50), P("Body.")];
        Assert.StartsWith("# Fast Line Recognition\n\n### 1. Introduction\n\n", MarkdownDocument.Finish([big], MarkdownOptions.Default)[0]);

        List<PageElement> even = [H("Section 1: Digital documents", 20), H("1. Introduction", 20, 50)];
        Assert.StartsWith("## Section 1", MarkdownDocument.Finish([even], MarkdownOptions.Default)[0]);

        List<PageElement> later = [H("Fast Line Recognition", 30), H("1. Introduction", 20, 50)];
        Assert.StartsWith("## Fast Line Recognition", MarkdownDocument.Finish([later], MarkdownOptions.Default, first: false)[0]);
        Assert.StartsWith("## Fast Line Recognition", MarkdownDocument.Finish([later], MarkdownOptions.Default with { DocTitle = false })[0]);
    }

    [Fact]
    public void ATableSplitByAPageBreakIsRejoined()
    {
        List<PageElement> First() => [P("Before the table."), Tab(0, 160, ("Engine", "Pages/s"), ("Nano", "49"), ("Other", "3")), P("Page 1", "page_furniture")];
        List<PageElement> Second() => [Tab(0, 162, ("Engine", "Pages/s"), ("Third", "7"), ("Fourth", "1")), P("After the table.")];

        List<PageElement> a = First(), b = Second();
        var merge = MarkdownOptions.Default with { MergeTables = true };
        string[] md = MarkdownDocument.Finish([a, b], merge);
        Assert.Equal(
            "Before the table.\n\n\n" + StyledTable
            + Row("Engine", "Pages/s") + Row("Nano", "49") + Row("Other", "3") + Row("Third", "7") + Row("Fourth", "1") + "</table>",
            md[0]);
        Assert.Equal("After the table.", md[1]);

        // Again: the same result, not the rows twice. Without merging, the pages as recognized.
        MarkdownDocument.Finish([a, b], merge);
        Assert.Equal(5, a[1].Table!.Rows.Count);
        md = MarkdownDocument.Finish([a, b], MarkdownOptions.Default);
        Assert.Equal(3, a[1].Table!.Rows.Count);
        Assert.StartsWith("\n" + StyledTable, md[1]);

        // Text after the first table ends it.
        List<PageElement> c = [Tab(0, 160, ("Engine", "Pages/s"), ("Nano", "49")), P("Closing words.")];
        md = MarkdownDocument.Finish([c, Second()], merge);
        Assert.Contains("<table", md[1], StringComparison.Ordinal);
    }

    [Fact]
    public void RepeatedHeadersAreDetectedRowByRow()
    {
        var a = new TableGrid(2, [new([new("A"), new("B")], true), new([new("1"), new("2")], false)]);
        var b = new TableGrid(2, [new([new("Ａ"), new(" B ")], true), new([new("3"), new("4")], false)]);
        Assert.Equal((1, true), TableMerger.HeaderRows(a, b));
        var c = new TableGrid(2, [new([new("x"), new("y")], true)]);
        Assert.Equal((0, false), TableMerger.HeaderRows(a, c));
    }

    [Fact]
    public void NanoTablesBecomePaddleTables()
    {
        const string html = "<table>\n<tr><th rowspan=\"2\">Region</th><th colspan=\"2\">Sales &amp; costs</th></tr>\n"
                            + "<tr><th>Q1</th><th>Q2</th></tr>\n<tr><td>North<br>(new)</td><td>1 &lt; 2</td><td></td></tr>\n</table>";
        TableGrid g = PageMarkdown.ParseTable(html);
        Assert.Equal(3, g.Columns);
        Assert.Equal(3, g.Rows.Count);
        Assert.True(g.Rows[0].Header && g.Rows[1].Header && !g.Rows[2].Header);
        Assert.Equal(new GridCell("Region", 1, 2), g.Rows[0].Cells[0]);
        Assert.Equal(new GridCell("Sales & costs", 2, 1), g.Rows[0].Cells[1]);
        Assert.Equal("North (new)", g.Rows[2].Cells[0].Text);
        Assert.Equal(
            "\n\n<table><tr><td rowspan=\"2\">Region</td><td colspan=\"2\">Sales &amp; costs</td></tr><tr><td>Q1</td><td>Q2</td></tr>"
            + "<tr><td>North (new)</td><td>1 &lt; 2</td><td></td></tr></table>",
            MarkdownWriter.PaddleTable(g, pretty: false));
    }

    [Fact]
    public void NanoBlocksMapOntoPaddleLabels()
    {
        static Seg S(string t, int line, float y, double size = 12) =>
            new() { Text = t, Box = [10, y, 300, y + 12], Size = size, Line = line, Source = "ocr" };
        var page = new Page
        {
            Width = 400, Height = 600, Source = "text",
            Segs =
            [
                S("Running head", 0, 5), S("2. Method", 1, 40, 18), S("We read every line of the page and recog-", 2, 70),
                S("nise it.", 3, 85), S("a) first item", 4, 110), S("bullet item", 5, 125), S("Figure 1: A caption.", 6, 150),
                S("$$x^{2}$$ (3)", 7, 170), S("12", 8, 580),
            ],
            Blocks =
            [
                new Block("page_furniture", [0], [10, 5, 300, 17]),
                new Block("heading", [1], [10, 40, 300, 52]),
                new Block("text", [2, 3], [10, 70, 300, 97]),
                new Block("list", [4], [10, 110, 300, 122]),
                new Block("list", [5], [10, 125, 300, 137]),
                new Block("caption", [6], [10, 150, 300, 162]),
                new Block("equation", [7], [10, 170, 300, 182]),
                new Block("page_furniture", [8], [10, 580, 300, 592]),
            ],
        };
        page.Html = Render.PageHtml(page);
        List<PageElement> el = PageMarkdown.Elements(page);
        Assert.Equal([ElementKind.Paragraph, ElementKind.Heading, ElementKind.Paragraph, ElementKind.List, ElementKind.List,
            ElementKind.Caption, ElementKind.Equation, ElementKind.Paragraph], el.Select(e => e.Kind));
        Assert.True(el[0].Furniture && el[7].Furniture);
        Assert.Equal(18f, el[1].LineHeight);
        Assert.Equal(
            "### 2. Method\n\nWe read every line of the page and recognise it.\n\na) first item\n\nbullet item\n\n"
            + "<div style=\"text-align: center;\">Figure 1: A caption.</div>\n\n\n$$x^{2}$$ (3)",
            PageMarkdown.Write(page));
        Assert.Equal(Letters(HtmlWords(page.Html)), Letters(MarkdownWords(PageMarkdown.Write(page, keepFurniture: true))));
    }

    // ------------------------------------------------------------------ the corpus: markdown words == HTML words

    public static TheoryData<string> Documents() => PipelineParityTests.Documents();

    [Theory]
    [MemberData(nameof(Documents))]
    public void MarkdownSaysWhatTheHtmlSays(string doc)
    {
        string models = TestData.RequireModels();
        var replay = new ReplayModels(doc, models);
        var conv = new Converter(models, 1, replay);
        foreach (var (index, page) in conv.Convert(PipelineParityTests.DocumentPath(doc)))
        {
            string md = PageMarkdown.Write(page, MarkdownOptions.Default, keepFurniture: true);
            string want = Letters(HtmlWords(page.Html)), got = Letters(MarkdownWords(md));
            Assert.True(want == got, $"{doc} p{index}: the markdown's text differs from the HTML's\n{FirstDiff(got, want)}");
            // without furniture: exactly the page_furniture blocks' text goes
            string bare = Letters(MarkdownWords(PageMarkdown.Write(page)));
            int furniture = page.Blocks.Where(b => b.Label == "page_furniture").Sum(b => Letters(Render.BlockText(page, b.Segs)).Length);
            Assert.Equal(got.Length - furniture, bare.Length);
        }
    }

    private static string FirstDiff(string got, string want)
    {
        int i = 0;
        while (i < got.Length && i < want.Length && got[i] == want[i]) i++;
        int s = System.Math.Max(0, i - 80);
        return $"  MD   ...{got[s..System.Math.Min(got.Length, i + 80)]}\n  HTML ...{want[s..System.Math.Min(want.Length, i + 80)]}";
    }

    [GeneratedRegex("<[^>]+>")]
    private static partial Regex Tag();

    [GeneratedRegex("</?(?:table|tr|td|div)\\b[^>]*>")]
    private static partial Regex MarkdownTag();

    [GeneratedRegex("^#+ ", RegexOptions.Multiline)]
    private static partial Regex Hashes();

    /// <summary>The HTML's text: tags removed, entities decoded.</summary>
    private static string HtmlWords(string html) => WebUtility.HtmlDecode(Tag().Replace(html, " "));

    /// <summary>The markdown's text: heading hashes and the table / caption markup removed, the cells' entities decoded.</summary>
    private static string MarkdownWords(string md) => Hashes().Replace(MarkdownTag().Replace(md, " "), "")
        .Replace("&lt;", "<", StringComparison.Ordinal).Replace("&gt;", ">", StringComparison.Ordinal).Replace("&amp;", "&", StringComparison.Ordinal);

    /// <summary>
    /// A text's characters without whitespace and full stops: the words and their order, blind to the two edits PaddleOCR's
    /// <c>format_title</c> makes to a heading (a space after its number, its trailing dots trimmed).
    /// </summary>
    private static string Letters(string text) => string.Concat(text.Where(c => !char.IsWhiteSpace(c) && c != '.'));
}
