using System.Globalization;
using System.Text;
using NanoOcr.Imaging;
using NanoOcr.Pdf;

namespace NanoOcr.Tests;

/// <summary>
/// What the text layer needs from a PDF, on documents written here: the characters PDFium invents (spaces, line ends) and its order,
/// what is drawn in forms, hidden content, Type 3 fonts, addresses, page frames, limits, and reading from several threads.
/// </summary>
public class PdfReadingTests
{
    private const string Helvetica = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

    /// <summary>A one-page PDF. The page is object 3, its content 4, the first of <paramref name="objects"/> 5.</summary>
    private static byte[] Pdf(string content, string resources = "/Font << /F1 5 0 R >>", string page = "/MediaBox [0 0 612 792]",
        string catalog = "", params string[] objects)
    {
        if (objects.Length == 0) objects = [Helvetica];
        string[] all =
        [
            $"<< /Type /Catalog /Pages 2 0 R {catalog} >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            $"<< /Type /Page /Parent 2 0 R /Contents 4 0 R /Resources << {resources} >> {page} >>", Stream("", content), .. objects,
        ];
        var b = new StringBuilder("%PDF-1.7\n");
        var at = new List<int>();
        for (int i = 0; i < all.Length; i++)
        {
            at.Add(b.Length);
            b.Append(CultureInfo.InvariantCulture, $"{i + 1} 0 obj\n{all[i]}\nendobj\n");
        }

        int xref = b.Length;
        b.Append(CultureInfo.InvariantCulture, $"xref\n0 {all.Length + 1}\n0000000000 65535 f \n");
        foreach (int o in at) b.Append(CultureInfo.InvariantCulture, $"{o:D10} 00000 n \n");
        b.Append(CultureInfo.InvariantCulture, $"trailer\n<< /Size {all.Length + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");
        return Encoding.Latin1.GetBytes(b.ToString());
    }

    private static string Stream(string dictionary, string data) => $"<< {dictionary} /Length {data.Length} >>\nstream\n{data}\nendstream";

    private static RenderedPage Load(byte[] pdf, bool render = false)
    {
        using PdfDocument doc = PdfDocument.Open(pdf);
        return PdfPage.LoadPage(doc, 0, render: render, keepShrikeRaw: true);
    }

    private static string Text(byte[] pdf) => string.Concat(Load(pdf).Chars.Text);

    private static int Dark(GrayImage g, int x0, int y0, int x1, int y1)
    {
        int n = 0;
        for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++)
            if (g.Pixels[y * g.Width + x] < 128) n++;
        return n;
    }

    [Fact]
    public void AGapBecomesASpaceAndANewLineALineEnd()
    {
        Chars c = Load(Pdf("BT /F1 12 Tf 72 700 Td (Two) Tj 40 0 Td (words) Tj -40 -14 Td (below) Tj ET")).Chars;
        Assert.Equal("Two words\r\nbelow", string.Concat(c.Text));
        Assert.Equal([3, 9, 10], Enumerable.Range(0, c.Count).Where(i => c.Generated[i]));
    }

    [Fact]
    public void AKerningNumberWideEnoughIsASpace()
    {
        Assert.Equal("ab cd", Text(Pdf("BT /F1 12 Tf 72 700 Td [(ab) -400 (cd)] TJ ET")));
        Assert.Equal("abcd", Text(Pdf("BT /F1 12 Tf 72 700 Td [(ab) -40 (cd)] TJ ET")));
    }

    [Fact]
    public void AWordDrawnTwiceIsReadOnce() =>
        Assert.Equal("Bold", Text(Pdf("BT /F1 12 Tf 72 700 Td (Bold) Tj 0.2 0 Td (Bold) Tj ET")));

    [Fact]
    public void WindowsCodesReadAsCharacters() =>
        Assert.Equal("\u201Cq\u201D \u2013 \u2026", Text(Pdf("BT /F1 12 Tf 72 700 Td (\\223q\\224 \\226 \\205) Tj ET")));

    [Fact]
    public void ArabicIsReadInLogicalOrder()
    {
        // the codes 1..3 are drawn left to right; on paper that is the word read right to left
        string map = Stream("", "begincmap 1 begincodespacerange <00> <ff> endcodespacerange 3 beginbfchar <01> <0645> <02> <0644> <03> <0633> endbfchar endcmap");
        string font = "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /FirstChar 1 /LastChar 3 /Widths [600 600 600] /ToUnicode 6 0 R >>";
        Assert.Equal("\u0633\u0644\u0645", Text(Pdf("BT /F1 12 Tf 72 700 Td <010203> Tj ET", objects: [font, map])));
    }

    [Fact]
    public void WhatAFormDrawsIsWhereThePageShowsIt()
    {
        // the form is drawn at half size, 100 pt right and 400 pt up
        string form = Stream("/Type /XObject /Subtype /Form /BBox [0 0 600 600] /Resources << /Font << /F1 5 0 R >> >>",
            "BT /F1 24 Tf 40 100 Td (Form) Tj ET 0 0 400 1 re f");
        RenderedPage p = Load(Pdf("q 0.5 0 0 0.5 100 400 cm /X1 Do Q", "/XObject << /X1 6 0 R >>", objects: [Helvetica, form]), render: true);
        Assert.Equal("Form", string.Concat(p.Chars.Text));
        double s = p.Scale;   // within a tenth of a pixel: the page is stretched to whole pixels
        Assert.Equal((100 + 20) * s, p.Chars.Origin[0][0], 0.1);
        Assert.Equal((792 - 450) * s, p.Chars.Origin[0][1], 0.1);
        Assert.Equal(12, p.Chars.Size[0] / s, 0.1);
        Assert.All(p.Chars.Invisible, i => Assert.False(i));
        Assert.Empty(p.Rules);   // as Python: the page's rules are those outside forms, the marks' (here) are all
        ShrikeRule marked = Assert.Single(ShrikeExtract.ExtractPage(p.Chars.ShrikeRaw!).Rules);
        Assert.Equal((100.0, 300.0), (Math.Round(marked.X0, 2), Math.Round(marked.X1, 2)));
    }

    [Fact]
    public void HiddenOptionalContentIsNotInTheTextLayer()
    {
        byte[] pdf = Pdf("BT /F1 12 Tf 72 700 Td (seen) Tj ET /OC /Off BDC BT /F1 12 Tf 72 600 Td (hidden) Tj ET EMC",
            "/Font << /F1 5 0 R >> /Properties << /Off 6 0 R >>", catalog: "/OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >>",
            objects: [Helvetica, "<< /Type /OCG /Name (Off) >>"]);
        Assert.Equal("seen", Text(pdf));
    }

    [Fact]
    public void AType3GlyphWithoutABoxIsMeasuredByWhatItDraws()
    {
        string font = "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 0 0] /FontMatrix [0.01 0 0 0.01 0 0] /FirstChar 65 /LastChar 65 /Widths [80] "
            + "/Encoding << /Type /Encoding /Differences [65 /A] >> /CharProcs << /A 6 0 R >> /Resources << >> >>";
        RenderedPage p = Load(Pdf("BT /F1 10 Tf 100 500 Td (A) Tj ET", objects: [font, Stream("", "80 0 d0 10 0 50 70 re f")]));
        Assert.Equal("A", string.Concat(p.Chars.Text));
        double s = p.Scale;
        double[] want = [101 * s, (792 - 507) * s, 106 * s, (792 - 500) * s];
        for (int k = 0; k < 4; k++) Assert.Equal(want[k], p.Chars.Tight[0][k], 0.05 * s);
    }

    [Fact]
    public void AddressesInTheTextAreLinks()
    {
        List<float[]> links = Load(Pdf("BT /F1 12 Tf 72 700 Td (see https://example.com/a, or) Tj 0 -20 Td (mail me@example.org now) Tj 0 -20 Td (not@this) Tj ET"))
            .Chars.ShrikeRaw!.Links.Select(l => l.Select(v => (float)v).ToArray()).ToList();
        Assert.Equal(2, links.Count);
    }

    [Theory]
    [InlineData(0, 612, 792)]
    [InlineData(90, 792, 612)]
    [InlineData(180, 612, 792)]
    [InlineData(270, 792, 612)]
    public void ThePageIsDrawnAsShown(int rotate, int width, int height)
    {
        // a square at the bottom left of the crop box, which does not start at the origin
        byte[] pdf = Pdf("110 210 50 50 re f", page: $"/MediaBox [0 0 900 1200] /CropBox [100 200 712 992] /Rotate {rotate}");
        using PdfDocument doc = PdfDocument.Open(pdf);
        using var page = doc.GetPage(0);
        Assert.Equal((width, height, rotate), ((int)page.Width, (int)page.Height, page.Rotation));
        GrayImage g = page.Render(1);
        Assert.Equal((width, height), (g.Width, g.Height));
        (int x, int y) = rotate switch { 0 => (10, height - 60), 90 => (10, 10), 180 => (width - 60, 10), _ => (width - 60, height - 60) };
        Assert.Equal(2500, Dark(g, x, y, x + 50, y + 50));
        Assert.Equal(2500, Dark(g, 0, 0, width, height));
    }

    [Fact]
    public void APosterDrawnInStripsHasNoSeams()
    {
        // 5000 x 4000 pixels: two strips; a frame, a diagonal and text across their border
        const string content = "20 w 100 100 4800 3800 re S 3 w 100 100 m 4900 3900 l S BT /F1 900 Tf 200 300 Td (Seam) Tj ET";
        using PdfDocument doc = PdfDocument.Open(Pdf(content, page: "/MediaBox [0 0 5000 4000]"));
        using var page = doc.GetPage(0);
        GrayImage whole = page.Render(1);
        // the lower half on its own, in one piece
        using PdfDocument half = PdfDocument.Open(Pdf(content, page: "/MediaBox [0 0 5000 4000] /CropBox [0 0 5000 2000]"));
        using var lower = half.GetPage(0);
        GrayImage part = lower.Render(1);
        Assert.True(part.Pixels.AsSpan(0, 5000 * 2000).SequenceEqual(whole.Pixels.AsSpan(5000 * 2000, 5000 * 2000)));
        Assert.True(Dark(whole, 0, 0, 5000, 2000) > 100_000);
    }

    [Fact]
    public void FormsThatDrawFormsAreBounded()
    {
        // 61 KB would do; eight levels of ten make 10^8 drawings of the last form's text
        var objects = new List<string> { Helvetica };
        for (int i = 0; i < 8; i++)
            objects.Add(Stream($"/Type /XObject /Subtype /Form /BBox [0 0 600 800] /Resources << /XObject << /X {7 + i} 0 R >> >>",
                string.Concat(Enumerable.Repeat("/X Do ", 10))));
        objects.Add(Stream("/Type /XObject /Subtype /Form /BBox [0 0 600 800] /Resources << /Font << /F1 5 0 R >> >>", "BT /F1 9 Tf 50 50 Td (abcdefgh) Tj ET"));
        RenderedPage p = Load(Pdf("/X Do", "/XObject << /X 6 0 R >>", objects: [.. objects]));
        Assert.InRange(p.Chars.Count, 1, PageContent.MaxItems * 3);
    }

    [Fact]
    public void ADamagedFileIsAPdfException()
    {
        Assert.Throws<PdfException>(() => PdfDocument.Open("%PDF-1.7\nnothing more"u8.ToArray()));
        byte[] good = Pdf("BT /F1 12 Tf 72 700 Td (cut) Tj ET");
        Assert.Equal("cut", Text([.. good.AsSpan(0, good.Length - 60)]));   // no trailer: found by scanning
        using PdfDocument doc = PdfDocument.Open(good);
        Assert.Throws<PdfException>(() => doc.GetPage(1));
    }

    [Fact]
    public void PagesReadAtOnceGiveWhatTheyGiveOneByOne()
    {
        using PdfDocument doc = PdfDocument.Open(TestData.RequireDocument("digital.pdf"));
        RenderedPage[] want = [.. Enumerable.Range(0, doc.PageCount).Select(i => PdfPage.LoadPage(doc, i))];
        var got = new RenderedPage[doc.PageCount * 4];
        Parallel.For(0, got.Length, new ParallelOptions { MaxDegreeOfParallelism = 4 }, i => got[i] = PdfPage.LoadPage(doc, i % doc.PageCount));
        for (int i = 0; i < got.Length; i++)
        {
            RenderedPage w = want[i % doc.PageCount];
            Assert.Equal(w.Chars.Text, got[i].Chars.Text);
            Assert.Equal(w.Chars.Tight, got[i].Chars.Tight);
            Assert.True(w.Gray.Pixels.AsSpan(0, w.Gray.Width * w.Gray.Height).SequenceEqual(got[i].Gray.Pixels.AsSpan(0, w.Gray.Width * w.Gray.Height)));
        }
    }

    [Fact]
    public void NoNativePdfLibraryIsReferenced()
    {
        string deps = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "NanoOcr.Tests.deps.json"));
        Assert.Contains("X-Ray.Pdf", deps);
        Assert.DoesNotContain("pdfium", deps, StringComparison.OrdinalIgnoreCase);
    }
}
