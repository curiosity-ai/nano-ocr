using System.Text.Json;

namespace MynaOcr.Tests;

/// <summary>
/// render.py and export.py against Python on every corpus page (fixtures: tools/reference/dump_output.py): page_html at
/// every call the pipeline makes, page_html / block_text of the final pages, page_json as cli.py writes it, the CLI's
/// whole-document JSON. Exact string equality throughout.
/// </summary>
public sealed class OutputTests
{
    [Theory]
    [MemberData(nameof(OutputFixtures.DocumentData), MemberType = typeof(OutputFixtures))]
    public void PageHtmlAtEveryPipelineCall(string doc)
    {
        OutputFixtures.LoadVocab();
        using JsonDocument j = OutputFixtures.Load(doc, "render.json");
        int n = 0;
        foreach (JsonElement call in j.RootElement.EnumerateArray())
        {
            Page page = OutputFixtures.Page(call.GetProperty("page"));
            Assert.Equal(call.GetProperty("html").GetString(), Render.PageHtml(page));
            n++;
        }

        Assert.True(n > 0);
    }

    [Theory]
    [MemberData(nameof(OutputFixtures.DocumentData), MemberType = typeof(OutputFixtures))]
    public void FinalPagesHtmlTextAndJson(string doc)
    {
        OutputFixtures.LoadVocab();
        using JsonDocument j = OutputFixtures.Load(doc, "pages.json");
        var pages = new List<Page>();
        int k = 0;
        foreach (JsonElement p in j.RootElement.GetProperty("pages").EnumerateArray())
        {
            Page page = OutputFixtures.Page(p.GetProperty("page"));
            pages.Add(page);
            Assert.Equal(p.GetProperty("page_html").GetString(), Render.PageHtml(page));
            var texts = p.GetProperty("block_text").EnumerateArray().Select(t => t.GetString()!).ToList();
            Assert.Equal(texts, page.Blocks.Select(b => Render.BlockText(page, b.Segs)).ToList());
            Assert.Equal(p.GetProperty("page_json").GetString(), PyJson.Dumps(Export.PageJson(page, k)));
            k++;
        }

        Assert.Equal(j.RootElement.GetProperty("doc_json").GetString(),
            Export.DocumentJson(j.RootElement.GetProperty("file").GetString()!, pages));
    }

    [Fact]
    public void SyntheticPages()
    {
        OutputFixtures.LoadVocab();
        using JsonDocument j = JsonDocument.Parse(File.ReadAllBytes(TestData.RequireFixture("output/synth_render.json")));
        int n = 0;
        foreach (JsonElement c in j.RootElement.EnumerateArray())
        {
            Page page = OutputFixtures.Page(c.GetProperty("page"));
            string expected = c.GetProperty("page_html").GetString()!;
            Assert.True(expected == Render.PageHtml(page), $"case {n}: {expected}\n vs {Render.PageHtml(page)}");
            var texts = c.GetProperty("block_text").EnumerateArray().Select(t => t.GetString()!).ToList();
            Assert.Equal(texts, page.Blocks.Select(b => Render.BlockText(page, b.Segs)).ToList());
            string pj = c.GetProperty("page_json").GetString()!;
            using JsonDocument pd = JsonDocument.Parse(pj);
            int index = pd.RootElement.GetProperty("index").GetInt32();
            double dpi = pd.RootElement.GetProperty("dpi").GetDouble();
            Assert.Equal(pj, PyJson.Dumps(Export.PageJson(page, index, dpi)));
            n++;
        }

        Assert.True(n >= 600);
    }

    [Theory]
    [InlineData(200.0, "200.0")]
    [InlineData(0.1, "0.1")]
    [InlineData(1e16, "1e+16")]
    [InlineData(1234567890123456.0, "1234567890123456.0")]
    [InlineData(0.0001, "0.0001")]
    [InlineData(0.00001, "1e-05")]
    [InlineData(-1.5e-7, "-1.5e-07")]
    [InlineData(123.456, "123.456")]
    [InlineData(-0.0, "-0.0")]
    [InlineData(1.7976931348623157e308, "1.7976931348623157e+308")]
    [InlineData(5e-324, "5e-324")]
    public void FloatRepr(double x, string expected) => Assert.Equal(expected, PyJson.Repr(x));

    [Theory]
    [InlineData(0.125, 2, "0.12")]
    [InlineData(0.375, 2, "0.38")]
    [InlineData(2.675, 2, "2.67")]
    [InlineData(-0.001, 2, "-0.00")]
    [InlineData(612.0, 3, "612.000")]
    [InlineData(0.5, 0, "0")]
    [InlineData(1.5, 0, "2")]
    [InlineData(0.0, 2, "0.00")]
    public void FixedFormat(double x, int n, string expected) => Assert.Equal(expected, PyJson.Fixed(x, n));
}
