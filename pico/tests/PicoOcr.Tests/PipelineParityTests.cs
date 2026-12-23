using System.Text.Json;
using PicoOcr.Imaging;
using PicoOcr.Onnx;
using PicoOcr.Pdf;
using PicoOcr.Pipeline;
using Xunit;

namespace PicoOcr.Tests;

/// <summary>
/// The C# pipeline against the Python reference, stage by stage, on the test corpus (fixtures from
/// <c>tools/reference/dump_pipeline.py</c>). Each stage is fed the reference's own input where
/// that isolates it — recognition reads the reference's boxes — and the whole page is compared at
/// the end.
/// </summary>
public class PipelineParityTests(ITestOutputHelper output)
{
    private static readonly Lazy<PicoOcrEngine> Engine = new(() => new PicoOcrEngine(new EngineOptions { Markdown = MarkdownOptions.Reference }));
    private static readonly Lazy<PicoOcrEngine> MathEngine = new(() => new PicoOcrEngine(new EngineOptions { Math = true, Markdown = MarkdownOptions.Reference }));

    public static TheoryData<string> Images => ["page_two_column", "page_rotated", "page_skewed", "page_chinese", "page_math"];

    public static TheoryData<string> Pdfs => ["digital", "scanned"];

    private static JsonDocument? Reference(string name, string suffix = ".json")
    {
        string path = Path.Combine(TestData.Pipeline, name + suffix);
        return File.Exists(path) ? JsonDocument.Parse(File.ReadAllText(path)) : null;
    }

    private static GrayImage ToGray(Tensor t) =>
        new(t.Shape[1], t.Shape[0], t.ToLongArray().Select(v => (byte)v).ToArray());

    [Theory]
    [MemberData(nameof(Images))]
    public void ImageStagesMatch(string name)
    {
        using JsonDocument? reference = Reference(name);
        Assert.SkipWhen(reference is null, "Pipeline fixtures missing; run tools/reference/dump_pipeline.py.");
        JsonElement r = reference!.RootElement;
        Dictionary<string, Tensor> arrays = Npz.Load(Path.Combine(TestData.Pipeline, name + ".npz"));
        GrayImage gray = ImageIO.ReadPages(Path.Combine(TestData.Documents, name + ".png"))[0];
        PicoOcrEngine engine = Engine.Value;

        // Orientation and deskew: the upright page must be byte-identical.
        Assert.Equal(r.GetProperty("orientation").GetInt32(), engine.Orientation(gray));
        (GrayImage up, _, double skew) = engine.Upright(gray);
        Assert.Equal(r.GetProperty("skew").GetDouble(), skew, 9);
        GrayImage refUp = ToGray(arrays["upright"]);
        Assert.Equal(refUp.Width, up.Width);
        Assert.Equal(refUp.Height, up.Height);
        Assert.True(refUp.Pixels.AsSpan().SequenceEqual(up.Pixels), "upright page differs");

        // Detection.
        List<LineBox> boxes = engine.Detect(up);
        float[] refBoxes = arrays["boxes"].ToFloatArray();
        int n = refBoxes.Length / 5;
        Assert.Equal(n, boxes.Count);
        double worst = 0;
        for (int i = 0; i < n; i++)
        {
            float[] mine = [boxes[i].X0, boxes[i].Y0, boxes[i].X1, boxes[i].Y1, boxes[i].Score];
            for (int c = 0; c < 5; c++)
            {
                worst = Math.Max(worst, Math.Abs(mine[c] - refBoxes[(i * 5) + c]));
            }
        }

        output.WriteLine($"{name}: {n} boxes, worst coordinate difference {worst:E2} px");
        Assert.True(worst < 0.01, $"box coordinates differ by {worst}");

        // Recognition on the reference's own boxes.
        var refLineBoxes = Enumerable.Range(0, n).Select(i => new LineBox(refBoxes[i * 5], refBoxes[(i * 5) + 1], refBoxes[(i * 5) + 2], refBoxes[(i * 5) + 3], refBoxes[(i * 5) + 4])).ToList();
        LineReading[] rec = engine.Recognize(up, refLineBoxes);
        JsonElement[] refRec = r.GetProperty("rec").EnumerateArray().ToArray();
        Assert.Equal(refRec.Length, rec.Length);
        double worstConf = 0;
        for (int i = 0; i < rec.Length; i++)
        {
            Assert.Equal(refRec[i].GetProperty("text").GetString(), rec[i].Text);
            worstConf = Math.Max(worstConf, Math.Abs(refRec[i].GetProperty("conf").GetDouble() - rec[i].Conf));
            JsonElement[] toks = refRec[i].GetProperty("tokens").EnumerateArray().ToArray();
            Assert.Equal(toks.Length, rec[i].Tokens.Count);
            for (int k = 0; k < toks.Length; k++)
            {
                JsonElement[] t = toks[k].EnumerateArray().ToArray();
                if (t[0].ValueKind == JsonValueKind.String)
                {
                    Assert.Equal(t[0].GetString(), rec[i].Tokens[k].Text);
                }
                else
                {
                    Assert.Equal(t[0].GetInt32(), rec[i].Tokens[k].Id);
                }

                Assert.Equal(t[1].GetDouble(), rec[i].Tokens[k].X, 6);
            }
        }

        output.WriteLine($"{name}: {rec.Length} lines recognized identically; worst confidence difference {worstConf:E2}");
        Assert.True(worstConf < 1e-4);

        // The whole page.
        ComparePage(r.GetProperty("page"), engine.Process(gray), name);
    }

    [Fact]
    public void MathPageMatches()
    {
        using JsonDocument? reference = Reference("page_math", ".math.json");
        Assert.SkipWhen(reference is null, "Pipeline fixtures missing; run tools/reference/dump_pipeline.py.");
        GrayImage gray = ImageIO.ReadPages(Path.Combine(TestData.Documents, "page_math.png"))[0];
        ComparePage(reference!.RootElement.GetProperty("page"), MathEngine.Value.Process(gray), "page_math (math)");
    }

    // X-Ray.Pdf draws a PDF and PDFium drew the reference, so the models see slightly other pixels, and the glyphs of a standard font a
    // file does not embed have a stand-in's outlines. Text, order, blocks and markdown are still held to be equal; a run's box may be
    // this many points off, a line's box this many pixels and its confidence this much.
    private const double PdfRunBox = 0.6, PdfBox = 5, PdfConf = 0.2;

    [Theory]
    [MemberData(nameof(Pdfs))]
    public void PdfMatches(string name)
    {
        using JsonDocument? reference = Reference(name);
        Assert.SkipWhen(reference is null, "Pipeline fixtures missing; run tools/reference/dump_pipeline.py.");
        JsonElement r = reference!.RootElement;
        Dictionary<string, Tensor> renders = Npz.Load(Path.Combine(TestData.Pipeline, name + ".npz"));
        string path = Path.Combine(TestData.Documents, name + ".pdf");
        bool drawn = name != "scanned"; // the scan's page is one image at its own size: the same pixels, so the same everything
        using (PdfDocument doc = PdfDocument.Open(path))
        {
            JsonElement[] layers = r.GetProperty("layers").EnumerateArray().ToArray();
            Assert.Equal(layers.Length, doc.PageCount);
            for (int i = 0; i < doc.PageCount; i++)
            {
                using PdfPage page = doc.GetPage(i);
                GrayImage render = page.Render(200 / 72.0);
                GrayImage refRender = ToGray(renders[$"render{i}"]);
                Assert.Equal(refRender.Width, render.Width);
                Assert.Equal(refRender.Height, render.Height);
                int diff = 0, worst = 0;
                for (int p = 0; p < render.Pixels.Length; p++)
                {
                    int d = Math.Abs(render.Pixels[p] - refRender.Pixels[p]);
                    diff += d > 0 ? 1 : 0;
                    worst = Math.Max(worst, d);
                }

                output.WriteLine($"{name} page {i + 1}: render differs from pypdfium2's on {diff} of {render.Pixels.Length} pixels (worst {worst})");
                Assert.True(drawn || diff == 0, $"the scan's render differs on {diff} pixels");

                TextLayerResult tl = TextLayer.Read(page, page.Render(1.0), 1.0);
                JsonElement layer = layers[i];
                Assert.Equal(layer.GetProperty("trusted").GetBoolean(), tl.Trusted);
                Assert.Equal(layer.GetProperty("reason").GetString(), tl.Reason);
                JsonElement[] runs = layer.GetProperty("runs").EnumerateArray().ToArray();
                Assert.Equal(runs.Length, tl.Lines.Count);
                double worstRun = 0;
                for (int k = 0; k < runs.Length; k++)
                {
                    Assert.Equal(runs[k].GetProperty("text").GetString(), tl.Lines[k].Text);
                    double[] bbox = runs[k].GetProperty("bbox").EnumerateArray().Select(e => e.GetDouble()).ToArray();
                    for (int c = 0; c < 4; c++)
                    {
                        worstRun = Math.Max(worstRun, Math.Abs(bbox[c] - tl.Lines[k].BBox[c]));
                    }
                }

                output.WriteLine($"{name} page {i + 1}: {runs.Length} runs match, worst box difference {worstRun:0.###} pt");
                Assert.True(worstRun <= PdfRunBox, $"run boxes differ by {worstRun} pt");
            }
        }

        foreach (var (mode, key) in new[] { (ConvertMode.Auto, "auto"), (ConvertMode.Ocr, "ocr") })
        {
            var converter = new DocumentConverter(Engine.Value, mode: mode);
            var pages = converter.Convert(path).Select(p => p.Page).ToList();
            JsonElement[] refPages = r.GetProperty(key).EnumerateArray().ToArray();
            Assert.Equal(refPages.Length, pages.Count);
            for (int i = 0; i < pages.Count; i++)
            {
                ComparePage(refPages[i], pages[i], $"{name} {key} page {i + 1}", drawn ? PdfBox : 0.1, drawn ? PdfConf : 2e-4, pdf: drawn);
            }
        }
    }

    private void ComparePage(JsonElement expected, Page actual, string label, double box = 0.1, double conf = 2e-4, bool pdf = false)
    {
        Assert.Equal(expected.GetProperty("source").GetString(), actual.Source);
        Assert.Equal(expected.GetProperty("rotation").GetInt32(), actual.Rotation);
        Assert.Equal(expected.GetProperty("skew").GetDouble(), actual.Skew);
        Assert.Equal(expected.GetProperty("note").GetString(), actual.Note);
        JsonElement[] lines = expected.GetProperty("lines").EnumerateArray().ToArray();
        Assert.Equal(lines.Length, actual.Lines.Count);
        // the cells of a table row are ordered by their tops, which the stand-in font can swap by a pixel
        int[] wantOrder = RowOrder(lines.Select(l => l.GetProperty("box").EnumerateArray().Select(e => e.GetDouble()).ToArray()).ToList(), pdf);
        int[] gotOrder = RowOrder(actual.Lines.Select(l => l.Box.Select(v => (double)v).ToArray()).ToList(), pdf);
        double worstBox = 0, worstConf = 0;
        for (int i = 0; i < lines.Length; i++)
        {
            JsonElement line = lines[wantOrder[i]];
            var got = actual.Lines[gotOrder[i]];
            Assert.Equal(line.GetProperty("text").GetString(), got.Text);
            double[] want = line.GetProperty("box").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            for (int c = 0; c < 4; c++)
            {
                worstBox = Math.Max(worstBox, Math.Abs(want[c] - got.Box[c]));
            }

            worstConf = Math.Max(worstConf, Math.Abs(line.GetProperty("conf").GetDouble() - got.Conf));
        }

        Assert.Equal(expected.GetProperty("markdown").GetString(), actual.Markdown);
        JsonElement[] blocks = expected.GetProperty("blocks").EnumerateArray().ToArray();
        Assert.Equal(blocks.Length, actual.Blocks.Count);
        for (int i = 0; i < blocks.Length; i++)
        {
            Assert.Equal(blocks[i].GetProperty("label").GetString(), actual.Blocks[i].Label);
            string wantText = blocks[i].GetProperty("text").GetString()!, gotText = actual.Blocks[i].Text;
            if (pdf && actual.Blocks[i].Label == "Table")
            {
                Assert.Equal(wantText.Split('\n').Order(StringComparer.Ordinal), gotText.Split('\n').Order(StringComparer.Ordinal));
            }
            else
            {
                Assert.Equal(wantText, gotText);
            }

            double[] bbox = blocks[i].GetProperty("bbox").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            for (int c = 0; c < 4; c++)
            {
                worstBox = Math.Max(worstBox, Math.Abs(bbox[c] - actual.Blocks[i].BBox[c]));
            }
        }

        output.WriteLine($"{label}: {lines.Length} lines and {blocks.Length} blocks match; markdown identical; worst box difference {worstBox:0.###} px, worst confidence difference {worstConf:0.####}");
        Assert.True(worstBox <= box + 1e-9, $"boxes differ by {worstBox} px");
        Assert.True(worstConf <= conf, $"confidences differ by {worstConf}");
    }

    /// <summary>The lines' places, those of consecutive lines side by side sorted from left to right when <paramref name="rows"/>.</summary>
    private static int[] RowOrder(List<double[]> boxes, bool rows)
    {
        int[] order = Enumerable.Range(0, boxes.Count).ToArray();
        for (int i = 0, j; rows && i < order.Length; i = j)
        {
            j = i + 1;
            while (j < order.Length && Math.Min(boxes[i][3], boxes[j][3]) - Math.Max(boxes[i][1], boxes[j][1]) > (boxes[i][3] - boxes[i][1]) / 2)
            {
                j++;
            }

            Array.Sort(order, i, j - i, Comparer<int>.Create((a, b) => boxes[a][0].CompareTo(boxes[b][0])));
        }

        return order;
    }
}
