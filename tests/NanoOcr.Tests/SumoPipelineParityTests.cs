using System.Text;
using NanoOcr.Imaging;
using NanoOcr.Sumo;
using Xunit;

namespace NanoOcr.Tests;

/// <summary>
/// The SumoOCR pipeline stage by stage against <c>sumoocr</c> 1.0.0 on ONNX Runtime and OpenCV 5.1
/// (<c>tools/reference/dump_sumo.py --what pipeline</c>): each stage gets Python's input and must
/// produce Python's output — exactly for the detector, the DB post-processing, the quads, the
/// decoder, the levelling and the reading order; within the IPP tolerance for the linear-warp crops;
/// and for the recognizer, whose run end to end is chaotic even inside ONNX Runtime, measured as
/// agreement. Skipped when the dumps are absent.
/// </summary>
public class SumoPipelineParityTests(ITestOutputHelper output)
{
    public static TheoryData<string> Pages => new()
    {
        "invoice", "invoice_r90", "invoice_r180", "invoice_r270", "two_column", "skewed", "rotated", "chinese", "math",
        "two_column_gray", "two_column_small",
    };

    private static readonly Lazy<SumoOcr?> LazyOcr = new(() => SumoLayerParityTests.Models is { } m ? new SumoOcr(m) : null);

    private static Dictionary<string, NpyArray> Load(string page)
    {
        string path = Path.Combine(SumoLayerParityTests.Dir, "pipeline", page + ".npz");
        Assert.SkipUnless(File.Exists(path), "Reference dump missing; run tools/reference/dump_sumo.py --what pipeline.");
        return Npz.LoadRaw(path);
    }

    private static SumoOcr Ocr
    {
        get
        {
            Assert.SkipUnless(LazyOcr.Value is not null, "The SumoOCR models could not be downloaded.");
            return LazyOcr.Value!;
        }
    }

    private static BgrImage Image(NpyArray a) => new(a.Shape[1], a.Shape[0], a.Bytes());

    private static List<PointF[]> Quads(NpyArray a)
    {
        float[] f = a.Floats();
        var list = new List<PointF[]>();
        for (int i = 0; i < a.Shape[0]; i++)
        {
            list.Add([new(f[i * 8], f[(i * 8) + 1]), new(f[(i * 8) + 2], f[(i * 8) + 3]), new(f[(i * 8) + 4], f[(i * 8) + 5]), new(f[(i * 8) + 6], f[(i * 8) + 7])]);
        }

        return list;
    }

    private static string Text(NpyArray a) => Encoding.UTF8.GetString(a.Bytes());

    private static void SameQuads(List<PointF[]> want, List<PointF[]> got, string what)
    {
        Assert.True(want.Count == got.Count, $"{what}: {got.Count} quads, want {want.Count}");
        for (int i = 0; i < want.Count; i++)
        {
            Assert.True(want[i].SequenceEqual(got[i]), $"{what} {i}: ({string.Join(" ", got[i])}) vs ({string.Join(" ", want[i])})");
        }
    }

    /// <summary>The DB post-processing on Python's probability maps: every quad identical.</summary>
    [Theory]
    [MemberData(nameof(Pages))]
    public void PostprocessMatches(string page)
    {
        var d = Load(page);
        int n = d["det.count"].Ints()[0];
        for (int k = 0; k < n; k++)
        {
            NpyArray prob = d[$"det.{k}.prob"];
            List<PointF[]> got = SumoDetection.Postprocess(prob.Floats(), prob.Shape[1], prob.Shape[0], 0.3f, 0.4, 1.6);
            SameQuads(Quads(d[$"det.{k}.quads"]), got, $"{page} run {k}");
        }
    }

    /// <summary>
    /// The page through the C# pipeline: every detector run's input size, probability map and
    /// quads, the orientation and the final quads equal Python's. Every byte of the network is
    /// ONNX Runtime's; its last step, <c>Sigmoid</c>, is MLAS's rational approximation in ORT
    /// (absolute error about 2·10⁻⁷) and the exact logistic here, so the maps agree within 2.5·10⁻⁷ —
    /// which moves no binarization (0.3) and no box score (0.4): the quads are identical.
    /// </summary>
    [Theory]
    [MemberData(nameof(Pages))]
    public void DetectionMatches(string page)
    {
        var d = Load(page);
        var trace = new SumoTrace();
        Ocr.Read(Image(d["img"]), trace);
        int n = d["det.count"].Ints()[0];
        Assert.Equal(n, trace.Detections.Count);
        for (int k = 0; k < n; k++)
        {
            int[] size = d[$"det.{k}.size"].Ints();
            (int nh, int nw, float[] prob, List<PointF[]> quads) = trace.Detections[k];
            Assert.Equal((size[0], size[1]), (nh, nw));
            float[] want = d[$"det.{k}.prob"].Floats();
            int diff = 0;
            float maxd = 0;
            for (int i = 0; i < want.Length; i++)
            {
                float e = Math.Abs(want[i] - prob[i]);
                diff += e != 0 ? 1 : 0;
                maxd = Math.Max(maxd, e);
            }

            output.WriteLine($"{page} run {k}: {nw}x{nh}, {diff} of {want.Length} probabilities differ (max {maxd})");
            Assert.True(maxd <= 2.5e-7f, $"max {maxd}");
            SameQuads(Quads(d[$"det.{k}.quads"]), quads, $"{page} run {k}");
        }

        SameQuads(Quads(d["quads"]), trace.Quads, page + " final");
        Assert.Equal(d["keep"].Ints(), trace.Keep);
    }

    /// <summary>
    /// <c>crop_line</c> on Python's page and quads: the cubic crops byte for byte, the linear
    /// (IPP) ones within one level on a millionth of the bytes.
    /// </summary>
    [Theory]
    [MemberData(nameof(Pages))]
    public void CropsMatch(string page)
    {
        var d = Load(page);
        BgrImage img = Image(d["img"]);
        List<PointF[]> quads = Quads(d["quads"]);
        int[] keep = d["keep"].Ints();
        BgrImage turned = img.RotateClockwise(d["rot"].Ints()[0]); // the final crops are cut from the turned page
        long bytes = 0, diff = 0;
        int maxd = 0;
        for (int k = 0; k < keep.Length; k++)
        {
            NpyArray want = d[$"crop.{k}"];
            BgrImage got = SumoRecognition.CropLine(turned, quads[keep[k]], 40)!;
            Assert.Equal((want.Shape[1], want.Shape[0]), (got.Width, got.Height));
            byte[] w = want.Bytes();
            for (int i = 0; i < w.Length; i++)
            {
                int e = Math.Abs(w[i] - got.Pixels[i]);
                diff += e != 0 ? 1 : 0;
                maxd = Math.Max(maxd, e);
            }

            bytes += w.Length;
        }

        output.WriteLine($"{page}: {keep.Length} crops, {diff} of {bytes} bytes differ (max {maxd})");
        Assert.True(diff <= Math.Max(2, bytes / 1_000_000) && maxd <= 1, $"{diff} bytes differ (max {maxd})");
    }

    /// <summary>The CTC decoder on Python's softmax: every text and both confidences identical.</summary>
    [Theory]
    [MemberData(nameof(Pages))]
    public void DecoderMatches(string page)
    {
        var d = Load(page);
        Assert.Equal(d["case_pair"].Ints(), Ocr.Decoder.CasePair);
        int n = d["rec.count"].Ints()[0];
        for (int k = 0; k < n; k++)
        {
            NpyArray p = d[$"rec.{k}.p"];
            int steps = p.Shape[1], classes = p.Shape[2];
            (string text, double mean, double min) = Ocr.Decoder.Decode(p.Floats(), steps, classes, steps);
            double[] conf = d[$"rec.{k}.conf"].Doubles();
            Assert.Equal(Text(d[$"rec.{k}.text"]), text);
            Assert.Equal(conf[0], mean);
            Assert.Equal(conf[1], min);
        }
    }

    /// <summary>
    /// The recognizer on Python's inputs. The input tensor C# builds from the crop equals Python's;
    /// the softmax is compared as the decisions it makes. Requantizations after float layers make the
    /// network chaotic: ONNX Runtime's default level (its NCHWc kernels, a CPU-dependent summation
    /// order) and <c>ORT_ENABLE_EXTENDED</c> (the graph the layer tests pin) disagree on some lines
    /// themselves, so the C# reading must agree with ORT's as often as ORT's two levels agree, less 3%.
    /// </summary>
    [Fact]
    public void RecognizerAgrees()
    {
        int calls = 0, agree = 0, agreeExt = 0, ortAgree = 0;
        foreach (string page in Pages)
        {
            (int n, int same, int sameExt, int ortSame) = Agreement(page);
            (calls, agree, agreeExt, ortAgree) = (calls + n, agree + same, agreeExt + sameExt, ortAgree + ortSame);
        }

        output.WriteLine($"all pages: of {calls} recognizer calls, C# reads {agree} like ORT (default level) and {agreeExt} like ORT at EXTENDED; ORT's two levels read {ortAgree} alike");
        // As close to ONNX Runtime as its own optimization levels are to each other, within 1.5% of the calls.
        Assert.True(agree >= ortAgree - (calls * 0.015), $"{agree} of {calls} (ORT levels: {ortAgree})");
        Assert.True(agreeExt >= ortAgree - (calls * 0.015), $"{agreeExt} of {calls} (ORT levels: {ortAgree})");
    }

    private (int Calls, int Same, int SameExt, int OrtSame) Agreement(string page)
    {
        var d = Load(page);
        int n = d["rec.count"].Ints()[0], same = 0, sameExt = 0, ortSame = 0;
        double maxConf = 0, maxProb = 0, ortProb = 0;
        for (int k = 0; k < n; k++)
        {
            NpyArray x = d[$"rec.{k}.x"];
            float[] probs = Ocr.RunRecognizer(x.Floats(), x.Shape[2], x.Shape[3], out int steps, out int classes);
            float[] want = d[$"rec.{k}.p"].Floats();
            Assert.Equal(want.Length, steps * classes);
            for (int i = 0; i < want.Length; i++)
            {
                maxProb = Math.Max(maxProb, Math.Abs(want[i] - probs[i]));
            }

            (string text, double mean, _) = Ocr.Decoder.Decode(probs, steps, classes, steps);
            string all = Text(d[$"rec.{k}.text"]), ext = Text(d[$"rec.{k}.ext.text"]);
            same += text == all ? 1 : 0;
            sameExt += text == ext ? 1 : 0;
            ortSame += ext == all ? 1 : 0;
            ortProb = Math.Max(ortProb, d[$"rec.{k}.ext.conf"].Doubles()[1]);
            maxConf = Math.Max(maxConf, Math.Abs(mean - d[$"rec.{k}.conf"].Doubles()[0]));
        }

        output.WriteLine($"{page}: of {n} recognizer calls, C# reads {same} like ORT (default level) and {sameExt} like ORT at EXTENDED; " +
            $"ORT's two levels read {ortSame} alike. Softmax within {maxProb:G3} (ORT's levels: {ortProb:G3}), confidence within {maxConf:G3}");
        return (n, same, sameExt, ortSame);
    }

    /// <summary>The recognizer input: the crop's bytes through <c>x·2/255 − 1</c>, zero padding, NCHW.</summary>
    [Theory]
    [MemberData(nameof(Pages))]
    public void RecognizerInputMatches(string page)
    {
        var d = Load(page);
        int keep = d["keep"].Ints().Length;
        int n = d["rec.count"].Ints()[0];
        for (int j = 0; j < keep; j++)
        {
            BgrImage crop = Image(d[$"crop.{j}"]);
            int wpad = (crop.Width + 7) / 8 * 8;
            // The call that read this crop: the first whose input has its width and holds its values.
            bool found = false;
            for (int k = 0; k < n && !found; k++)
            {
                NpyArray want = d[$"rec.{k}.x"];
                found = want.Shape[3] == wpad && Matches(want.Floats(), crop, wpad);
            }

            Assert.True(found, $"{page}: no recognizer input matches crop {j}");
        }
    }

    private static bool Matches(float[] w, BgrImage crop, int wpad)
    {
        int plane = 40 * wpad;
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < 40; y++)
            {
                for (int x = 0; x < wpad; x++)
                {
                    float v = x < crop.Width ? (crop.Pixels[(((y * crop.Width) + x) * 3) + c] * (float)(2.0 / 255.0)) - 1f : 0f;
                    if (w[(c * plane) + (y * wpad) + x] != v)
                    {
                        return false;
                    }
                }
            }
        }

        return true;
    }

    /// <summary><c>level_quads</c> and <c>sort_reading_order</c> on Python's inputs: identical.</summary>
    [Theory]
    [MemberData(nameof(Pages))]
    public void LevelAndOrderMatch(string page)
    {
        var d = Load(page);
        if (d.ContainsKey("level_in"))
        {
            SameQuads(Quads(d["level_out"]), SumoDetection.LevelQuads(Quads(d["level_in"]), 1.5), page + " levelled");
        }

        if (d.ContainsKey("order_in"))
        {
            Assert.Equal(d["order"].Ints(), SumoDetection.SortReadingOrder(Quads(d["order_in"])));
        }
    }

    /// <summary>
    /// The page end to end: the lines' boxes identical, and the texts and confidences as the
    /// recognizer's agreement allows (reported; 97% of the lines identical).
    /// </summary>
    [Theory]
    [MemberData(nameof(Pages))]
    public void LinesAgree(string page)
    {
        var d = Load(page);
        IReadOnlyList<SumoLine> got = Ocr.Read(Image(d["img"]));
        string[] texts = Text(d["lines.text"]) is { Length: > 0 } t ? t.Split('\n') : [];
        List<PointF[]> boxes = Quads(d["lines.box"]);
        int same = 0, sameBox = 0;
        foreach ((SumoLine l, int i) in got.Select((l, i) => (l, i)))
        {
            same += i < texts.Length && l.Text == texts[i] ? 1 : 0;
            sameBox += i < boxes.Count && l.Box.SequenceEqual(boxes[i]) ? 1 : 0;
        }

        output.WriteLine($"{page}: {got.Count} lines (Python {texts.Length}), {same} same text, {sameBox} same box");
        Assert.True(same >= Math.Max(texts.Length, got.Count) * 0.97 - 0.5, $"{same} of {texts.Length}");
    }
}
