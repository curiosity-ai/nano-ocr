using NanoOcr.Imaging;
using NanoOcr.Onnx;
using NanoOcr.Pipeline;
using NanoOcr.Routing;

namespace NanoOcr.Tests;

/// <summary>
/// PicoOCR's page-type model as ported (<see cref="PageTypeModel"/>): on every page of tests/data, its input byte for byte
/// against PicoOCR's <c>pagetype_input.letterbox</c> (OpenCV INTER_AREA) and its probabilities against ONNX Runtime
/// (tests/fixtures/pagetype, tools/reference/dump_pagetype.py); the pipeline switch (<see cref="NanoOcrOptions.ClassifyPages"/>)
/// leaves the page's reading unchanged; the classifier's rules.
/// </summary>
public sealed class PageTypeTests
{
    public static TheoryData<string> Documents() => PipelineParityTests.Documents();

    private static List<GrayImage> Pages(string path)
    {
        if (PipelineOps.IsPdf(path))
        {
            using var pdf = Pdf.PdfDocument.Open(path);
            return [.. Enumerable.Range(0, pdf.PageCount).Select(i => PdfPage.LoadPage(pdf, i, PipelineOps.Dpi).Gray)];
        }

        return ImageReader.TiffFrames(path) ?? [ImageReader.ReadImage(path)];
    }

    private static readonly Lazy<PageTypeModel> Model = new(() => PageTypeModel.Load(new ModelProvider()));

    [Theory]
    [MemberData(nameof(Documents))]
    public void MatchesOnnxRuntime(string doc)
    {
        var want = Npz.Load(TestData.RequireFixture(Path.Combine("pagetype", doc + ".npz")));
        List<GrayImage> pages = Pages(PipelineParityTests.DocumentPath(doc));
        ReadOnlySpan<long> lb = want["input"].Longs;
        ReadOnlySpan<float> probs = want["probs"].Floats;
        Assert.Equal(want["probs"].Shape[0], pages.Count);
        const int n = PageTypeModel.Side * PageTypeModel.Side;
        double worst = 0;
        // a PDF's page is drawn by another renderer than Python's: its type is held, its probabilities within three hundredths
        bool pdf = PipelineOps.IsPdf(PipelineParityTests.DocumentPath(doc));
        for (int k = 0; k < pages.Count; k++)
        {
            float[] x = PageTypeModel.Input(pages[k]);
            for (int i = 0; i < n && !pdf; i++)
                Assert.True(x[i] == lb[k * n + i] / 255f, $"{doc} p{k}: input differs at {i}: {x[i] * 255} vs {lb[k * n + i]}");
            PageTypePrediction p = Model.Value.Predict(pages[k]);
            for (int c = 0; c < 4; c++) worst = System.Math.Max(worst, System.Math.Abs(p.Probabilities[c] - probs[k * 4 + c]));
            Assert.Equal(PageTypePrediction.FromProbabilities(probs.Slice(k * 4, 4).ToArray()).Type, p.Type);
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"{doc}: {pages.Count} pages, max |p - p_ort| = {worst:E2}");
        Assert.True(worst < (pdf ? 0.03 : 1e-4), $"{doc}: probabilities differ by {worst}");
    }

    [Theory]
    [InlineData("synth_table")]
    [InlineData("digital")]
    [InlineData("page_rotated")]
    public void ClassifyingLeavesTheReadingUnchanged(string doc)
    {
        string models = TestData.RequireModels();
        Converter Classifying() => new(models, new NanoOcrOptions { Provider = new ReplayModels(doc, models), Threads = 1, ClassifyPages = true, KeepImages = true, Reference = true });
        Converter conv = Classifying();
        Assert.NotNull(conv.PageType);
        var diffs = PipelineParityTests.Compare(doc, conv);
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(30)));
        foreach (var (_, page) in Classifying().Convert(PipelineParityTests.DocumentPath(doc)))
        {
            Assert.NotNull(page.Type);
            Assert.NotNull(page.Image);
            Assert.True(page.Timings.ContainsKey("type_ms"));
        }

        var plain = new Converter(models, 1, new ReplayModels(doc, models));
        Assert.Null(plain.PageType);
        Assert.All(plain.Convert(PipelineParityTests.DocumentPath(doc)), p => Assert.Null(p.Page.Type));
    }

    [Fact]
    public void ClassifierRules()
    {
        static Seg S(float y, double conf, float w = 300, string t = "some printed words here") =>
            new() { Text = t, Box = [10, y, 10 + w, y + 12], Size = 12, Conf = conf, Source = "ocr" };
        Page Of(List<Seg> segs, List<Block> blocks, PageTypePrediction? type = null) =>
            new() { Width = 1000, Height = 1400, Segs = segs, Blocks = blocks, Source = "ocr", Type = type };

        List<Seg> good = [.. Enumerable.Range(0, 10).Select(i => S(20 * i, 0.97))];
        Assert.Equal(PageCategory.PrintedText, PageClassifier.Classify(Of(good, [new Block("text", [.. Enumerable.Range(0, 10)], [0, 0, 1, 1])])).Category);
        Assert.Equal(PageCategory.TableOrComplex,
            PageClassifier.Classify(Of(good, [new Block("table", [0, 1, 2, 3, 4], [0, 0, 1, 1]), new Block("text", [5, 6, 7, 8, 9], [0, 0, 1, 1])])).Category);
        List<Seg> unread = [.. Enumerable.Range(0, 10).Select(i => S(40 * i, 0.4, 600))];
        Assert.Equal(PageCategory.Handwritten, PageClassifier.Classify(Of(unread, [])).Category);
        Assert.Equal(PageCategory.Mixed, PageClassifier.Classify(Of([S(0, 0.99)], [])).Category);

        // the model decides when the page carries its verdict
        var photo = PageTypePrediction.FromProbabilities([0.1f, 0.1f, 0.1f, 0.7f]);
        Assert.Equal(PageCategory.Photo, PageClassifier.Classify(Of([.. good.Take(5)], [], photo)).Category);
        var unsure = PageTypePrediction.FromProbabilities([0.3f, 0.3f, 0.2f, 0.2f]);
        Assert.Equal(PageCategory.PrintedText, PageClassifier.Classify(Of(good, [], unsure)).Category);   // read well: NanoOCR's reading stands
        Assert.Equal(PageCategory.Mixed, PageClassifier.Classify(Of(good, [], unsure), PageClassifierOptions.Default with { UnsureUsesReading = false }).Category);
        var printed = PageTypePrediction.FromProbabilities([0.9f, 0.05f, 0.03f, 0.02f]);
        Assert.Equal(PageCategory.Mixed, PageClassifier.Classify(Of(unread, [], printed)).Category);   // looks printed, read poorly
        Assert.Equal(PageCategory.PrintedText, PageClassifier.Classify(Of(good, [], printed)).Category);

        // tables read poorly go to the fallback too (CheckTableReading), unless switched off
        var table = PageTypePrediction.FromProbabilities([0.05f, 0.9f, 0.03f, 0.02f]);
        Assert.Equal(PageCategory.TableOrComplex, PageClassifier.Classify(Of(good, [], table)).Category);
        Assert.Equal(PageCategory.Mixed, PageClassifier.Classify(Of(unread, [], table)).Category);
        Assert.Equal(PageCategory.TableOrComplex,
            PageClassifier.Classify(Of(unread, [], table), PageClassifierOptions.Default with { CheckTableReading = false }).Category);

        // an unsure verdict keeps a confident reading of print or a table; not of handwriting, and not a poor reading
        var unsurePrinted = PageTypePrediction.FromProbabilities([0.35f, 0.3f, 0.2f, 0.15f]);
        var unsureTable = PageTypePrediction.FromProbabilities([0.3f, 0.35f, 0.2f, 0.15f]);
        var unsureHand = PageTypePrediction.FromProbabilities([0.3f, 0.2f, 0.35f, 0.15f]);
        Assert.Equal(PageCategory.PrintedText, PageClassifier.Classify(Of(good, [], unsurePrinted)).Category);
        Assert.Equal(PageCategory.TableOrComplex, PageClassifier.Classify(Of(good, [], unsureTable)).Category);
        Assert.Equal(PageCategory.Mixed, PageClassifier.Classify(Of(good, [], unsureHand)).Category);
        Assert.Equal(PageCategory.Mixed, PageClassifier.Classify(Of(unread, [], unsurePrinted)).Category);
        Assert.Equal(PageCategory.Mixed, PageClassifier.Classify(Of(good, [], unsurePrinted), PageClassifierOptions.Default with { UnsureUsesReading = false }).Category);

        // photos: a scene, a text-dense photo (receipt), and print the model took for a photo
        List<Seg> Lines(int n, double conf) => [.. Enumerable.Range(0, n).Select(i => S(20 * i, conf))];
        Assert.Equal(PageCategory.Photo, PageClassifier.Classify(Of(Lines(5, 0.9), [], photo)).Category);
        Assert.Equal(PageCategory.Photo, PageClassifier.Classify(Of(Lines(20, 0.5), [], photo)).Category);
        Assert.Equal(PageCategory.DocumentPhoto, PageClassifier.Classify(Of(Lines(20, 0.8), [], photo)).Category);
        Assert.Equal(PageCategory.Photo, PageClassifier.Classify(Of(Lines(9, 0.8), [], photo)).Category);
        Assert.Equal(PageCategory.PrintedText, PageClassifier.Classify(Of(Lines(20, 0.97), [], photo)).Category);
        Assert.Equal(PageCategory.Photo, PageClassifier.Classify(Of(Lines(20, 0.8), [], photo), PageClassifierOptions.Default with { DocumentPhotoLines = 0 }).Category);

        // the handwriting reader's share is measured
        List<Seg> hw = Lines(4, 0.9);
        hw[0].Hw = true;
        Assert.Equal(0.25, PageClassifier.Signals(Of(hw, [])).HandwritingShare);
    }

    [Fact]
    public void RoutingTable()
    {
        foreach (PageCategory c in Enum.GetValues<PageCategory>()) Assert.NotNull(PageRouting.Recommend(c));
        Assert.Equal(OcrEngine.NanoOcr, PageRouting.Recommend(PageCategory.PrintedText).Engine);
        Assert.Equal(new EngineRecommendation(OcrEngine.NanoOcr, true, PageRouting.Table[PageCategory.TableOrComplex].Reason), PageRouting.Recommend(PageCategory.TableOrComplex));
        Assert.Equal(OcrEngine.PaddleOcrVL, PageRouting.Recommend(PageCategory.Handwritten).Engine);
        Assert.Equal(OcrEngine.PaddleOcrVL, PageRouting.Recommend(PageCategory.Mixed).Engine);
        Assert.Equal(OcrEngine.PaddleOcrVL, PageRouting.Recommend(PageCategory.DocumentPhoto).Engine);
        Assert.Equal(OcrEngine.Florence2, PageRouting.Recommend(PageCategory.Photo).Engine);
        Assert.Equal(OcrEngine.PaddleOcrVL, PageRouting.Recommend(PageCategory.TableOrComplex, preferTableStructure: true).Engine);
        Assert.Equal(OcrEngine.NanoOcr, PageRouting.Recommend(PageCategory.PrintedText, preferTableStructure: true).Engine);
    }
}
