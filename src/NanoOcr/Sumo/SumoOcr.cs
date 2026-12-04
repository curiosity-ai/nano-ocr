using System.Buffers;
using NanoOcr.Core;
using NanoOcr.Imaging;
using NanoOcr.Onnx;
using NanoOcr.Pipeline;
using NanoOcr.Quantized;

namespace NanoOcr.Sumo;

/// <summary>One text line: its text, mean character confidence (0-1) and box (four points, clockwise from the top-left, in pixels of the input image).</summary>
public sealed record SumoLine(string Text, double Confidence, PointF[] Box);

/// <summary>
/// The settings of <c>SumoOCR.__init__</c>, with its defaults (the ones the package's benchmarks
/// were run with).
/// </summary>
public sealed record SumoOcrOptions
{
    /// <summary>Cap on the long side of the page the detector sees.</summary>
    public int MaxSide { get; init; } = 1280;

    /// <summary>Floor on the short side the detector sees (0: none).</summary>
    public int MinSide { get; init; }

    /// <summary>Cap on the detector's input pixels.</summary>
    public double MaxDetPixels { get; init; } = 6.0e6;

    /// <summary>Binarization threshold of the probability map.</summary>
    public float DetThresh { get; init; } = 0.3f;

    /// <summary>Minimum mean probability inside a box.</summary>
    public double BoxThresh { get; init; } = 0.4;

    /// <summary>The DB unclip ratio.</summary>
    public double UnclipRatio { get; init; } = 1.6;

    /// <summary>Lines whose mean character confidence is below this are dropped.</summary>
    public double TextScore { get; init; } = 0.85;

    /// <summary>Multiplier of the space class's probability before the CTC argmax.</summary>
    public double SpaceBias { get; init; } = 2.0;

    /// <summary>Box levelling's maximum growth (0: off).</summary>
    public double BoxLevel { get; init; } = 1.5;

    /// <summary>Detect sideways and upside-down pages.</summary>
    public bool Orient { get; init; } = true;

    /// <summary>Median line confidence under which an upside-down page is suspected.</summary>
    public double OrientConf { get; init; } = 0.92;

    /// <summary>Lines (the largest) read to decide the orientation.</summary>
    public int OrientSample { get; init; } = 10;

    /// <summary>Re-detect dense small print at a larger size.</summary>
    public bool Adaptive { get; init; } = true;

    /// <summary>Median line height (detector pixels) under which the page is re-detected.</summary>
    public double AdaptiveMedH { get; init; } = 13.0;

    /// <summary>The long side of the re-detection.</summary>
    public int AdaptiveMaxSide { get; init; } = 2400;
}

/// <summary>
/// SumoOCR tiny (<c>sumoocr</c>, docsumo): a page → its text lines, or one line crop → its text.
/// A port of <c>sumoocr/ocr.py</c>'s <c>SumoOCR</c> on NanoOCR's own INT8 engine
/// (<see cref="QdqSession"/>) and OpenCV ports; the models come from Hugging Face
/// (<see cref="SumoModels"/>). Thread-safe: pages may be read concurrently.
/// </summary>
public sealed class SumoOcr
{
    private readonly QdqSession _det;
    private readonly QdqSession _rec;
    private readonly CtcDecoder _decoder;
    private readonly byte[] _detLut = new byte[256];
    private readonly float[] _recLut = new float[256];

    /// <summary>Loads the two models of <paramref name="models"/>.</summary>
    public SumoOcr(SumoModels models, SumoOcrOptions? options = null, bool fusion = true)
    {
        Options = options ?? new SumoOcrOptions();
        Height = models.Height;
        // The package runs ONNX Runtime at its default level, whose channels-last layout changes the
        // order of the squeeze-excite means: the detector follows it, to the float.
        _det = new QdqSession(OnnxModel.Parse(models.Detector), fusion, MeanOrder.All);
        _rec = new QdqSession(OnnxModel.Parse(models.Recognizer), fusion);
        _decoder = new CtcDecoder(models.Classes, Options.SpaceBias);
        if (_det.InputQuantization is not { } dq)
        {
            throw new NotSupportedException("The SumoOCR detector quantizes its input first.");
        }

        // The inputs as Python computes them in float32; the detector's then through ONNX Runtime's
        // QuantizeLinear, so both are tables of the 256 byte values.
        const float K = (float)(2.0 / 255.0);
        for (int p = 0; p < 256; p++)
        {
            _detLut[p] = Requant.Quantize((p - 127.5f) * K, dq.Scale, dq.Zero); // cv2.dnn.blobFromImage
            _recLut[p] = (p * K) - 1f; // xb *= 2 / 255; xb -= 1 (the recognizer's first convolution is float)
        }
    }

    /// <summary>Downloads (once) and loads the models.</summary>
    public static SumoOcr Create(SumoOcrOptions? options = null, string? cacheFolder = null) => new(SumoModels.Load(cacheFolder), options);

    /// <summary>The settings.</summary>
    public SumoOcrOptions Options { get; }

    /// <summary>The recognizer's input height.</summary>
    public int Height { get; }

    internal CtcDecoder Decoder => _decoder;

    /// <summary>
    /// For profiles: called with a stage's name and its milliseconds (<c>det.resize</c>,
    /// <c>det.model</c>, <c>det.post</c>, <c>crops</c>, <c>rec</c>), and, when
    /// <see cref="OperatorTimer"/> is set too, with every operator's (model, kind, ms).
    /// </summary>
    public Action<string, double>? StageTimer { get; set; }

    /// <summary>For profiles: each operator of both models (model, operator kind, milliseconds).</summary>
    public Action<string, string, double>? OperatorTimer { get; set; }

    /// <summary>For profiles: <see cref="OperatorTimer"/> gets each node's name with its kind.</summary>
    public bool OperatorNames { get; set; }

    private long Tick() => StageTimer is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();

    private void Tock(string stage, long t0) => StageTimer?.Invoke(stage, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds);

    /// <summary>The page's text lines in reading order (<c>SumoOCR.__call__</c>).</summary>
    public IReadOnlyList<SumoLine> Read(string path) => Read(BgrImage.Read(path));

    /// <summary>The page's text, one line per detected line, in reading order (<c>read_text</c>).</summary>
    public string ReadText(BgrImage image) => string.Join("\n", Read(image).Select(l => l.Text));

    /// <inheritdoc cref="Read(string)"/>
    public IReadOnlyList<SumoLine> Read(BgrImage image) => Read(image, null);

    internal IReadOnlyList<SumoLine> Read(BgrImage image, SumoTrace? trace)
    {
        SumoOcrOptions o = Options;
        BgrImage img = image;
        int h = img.Height, w = img.Width;
        List<PointF[]> quads = Detect(img, trace);
        int rot = 0;
        if (o.Orient && Sideways(quads))
        {
            (List<BgrImage> sample, _) = Crops(img, Sample(quads).Select(i => quads[i]).ToList());
            rot = FlipBetter(sample) ? 90 : 270;
            img = img.RotateClockwise(rot);
            (h, w) = (img.Height, img.Width);
            quads = Detect(img, trace);
        }

        (List<BgrImage> crops, List<int> keep) = Crops(img, quads);
        var res = ReadCrops(crops);
        if (o.Orient && rot == 0 && res.Length > 0 && Py.Median(res.Select(r => r.Mean).ToArray()) < o.OrientConf)
        {
            List<PointF[]> kept = keep.Select(i => quads[i]).ToList();
            List<BgrImage> sample = Sample(kept).Select(i => crops[i]).ToList();
            if (FlipBetter(sample))
            {
                rot = 180;
                img = img.RotateClockwise(180);
                int hh = h, ww = w;
                quads = quads.Select(q => RotateQuad(q, 180, hh, ww)).ToList();
                (crops, keep) = Crops(img, quads);
                res = ReadCrops(crops);
            }
        }

        if (trace is not null)
        {
            trace.Rotation = rot;
            trace.Quads = quads;
            trace.Crops = crops;
            trace.Keep = keep;
            trace.Results = res;
        }

        List<PointF[]> boxes = o.BoxLevel > 0 ? SumoDetection.LevelQuads(quads, o.BoxLevel) : quads;
        var lines = new List<SumoLine>();
        var upright = new List<PointF[]>();
        for (int k = 0; k < keep.Count; k++)
        {
            string text = Py.Strip(res[k].Text);
            double conf = res[k].Mean;
            if (text.Length == 0 || conf < o.TextScore)
            {
                continue;
            }

            PointF[] q = boxes[keep[k]];
            upright.Add(q);
            if (rot != 0)
            {
                q = RotateQuad(q, (360 - rot) % 360, h, w);
            }

            lines.Add(new SumoLine(text, conf, q));
        }

        return SumoDetection.SortReadingOrder(upright).Select(i => lines[i]).ToArray();
    }

    /// <summary>
    /// One text-line crop of any size → (text, mean character confidence): resized to the
    /// recognizer's height (<c>INTER_AREA</c> when shrinking, else <c>INTER_CUBIC</c>) and read
    /// (<c>read_line</c>). No detection, no confidence filter.
    /// </summary>
    public (string Text, double Confidence) ReadLine(BgrImage crop)
    {
        int h = crop.Height, w = crop.Width;
        int nw = Math.Max(1, (int)Py.Round(w * Height / (double)h));
        BgrImage line = CvResize.Resize(crop, nw, Height, h > Height ? Interpolation.Area : Interpolation.Cubic);
        (string text, double mean, _) = Recognize(line);
        return (Py.Strip(text), mean);
    }

    // ------------------------------------------------------------------ detection

    /// <summary><c>_det_scale(h, w)</c>.</summary>
    internal double DetScale(int h, int w)
    {
        SumoOcrOptions o = Options;
        int longSide = Math.Max(h, w), shortSide = Math.Min(h, w);
        double s = o.MaxSide > 0 ? Math.Min(1.0, o.MaxSide / (double)longSide) : 1.0;
        if (o.MinSide > 0 && shortSide * s < o.MinSide)
        {
            s = o.MinSide / (double)shortSide;
        }

        if (o.MaxSide > 0 && longSide * s > o.MaxSide * 1.5)
        {
            s = o.MaxSide * 1.5 / longSide;
        }

        return s;
    }

    /// <summary>The detector's probability map for <paramref name="img"/> at <c>nh × nw</c> (<c>preprocess</c> and the model).</summary>
    internal float[] ProbabilityMap(BgrImage img, int nh, int nw)
    {
        long t0 = Tick();
        // cv2.resize of the colour page is three plane resizes (BgrImage.Resize); here the planes go
        // straight into the detector's quantized NHWC input through the byte table.
        int sw = img.Width, sh = img.Height, sn = sw * sh, n = nw * nh;
        var src = new GrayImage[3];
        var dst = new GrayImage[3];
        for (int c = 0; c < 3; c++)
        {
            src[c] = GrayImage.Rent(sw, sh);
            dst[c] = GrayImage.Rent(nw, nh);
        }

        byte[] px = img.Pixels, b0 = src[0].Pixels, b1 = src[1].Pixels, b2 = src[2].Pixels;
        Parallelism.For(sh, (long)sn * 2, (y0, y1) =>
        {
            for (int i = y0 * sw, e = y1 * sw; i < e; i++)
            {
                b0[i] = px[i * 3];
                b1[i] = px[(i * 3) + 1];
                b2[i] = px[(i * 3) + 2];
            }
        });
        if (nw == sw && nh == sh)
        {
            for (int c = 0; c < 3; c++)
            {
                src[c].Pixels.AsSpan(0, n).CopyTo(dst[c].Pixels);
            }
        }
        else
        {
            Parallelism.For(3, (long)sn * 3, (c0, c1) =>
            {
                for (int c = c0; c < c1; c++)
                {
                    CvResize.ResizeInto(src[c], dst[c], Interpolation.Linear);
                }
            });
        }

        byte[] x = ArrayPool<byte>.Shared.Rent(n * 3);
        byte[] lut = _detLut, d0 = dst[0].Pixels, d1 = dst[1].Pixels, d2 = dst[2].Pixels;
        Parallelism.For(nh, (long)n * 2, (y0, y1) =>
        {
            for (int i = y0 * nw, e = y1 * nw; i < e; i++)
            {
                x[i * 3] = lut[d0[i]];
                x[(i * 3) + 1] = lut[d1[i]];
                x[(i * 3) + 2] = lut[d2[i]];
            }
        });
        for (int c = 0; c < 3; c++)
        {
            src[c].Return();
            dst[c].Return();
        }

        Tock("det.resize", t0);
        t0 = Tick();
        Action<string, string, double>? op = OperatorTimer;
        QValue prob = _det.RunQuantized(x, 1, 3, nh, nw, timing: op is null ? null : (k, name, ms) => op("det", OperatorNames ? $"{k} {name}" : k, ms));
        ArrayPool<byte>.Shared.Return(x);
        float[] map = prob.ToLogicalFloats();
        prob.Release();
        Tock("det.model", t0);
        return map;
    }

    /// <summary><c>_detect_at(img, scale)</c>.</summary>
    internal (List<PointF[]> Quads, int Nh, int Nw) DetectAt(BgrImage img, double scale, SumoTrace? trace = null)
    {
        SumoOcrOptions o = Options;
        int h = img.Height, w = img.Width;
        (int nh, int nw) = SumoDetection.InputSize(h, w, scale, o.MaxDetPixels);
        float[] prob = ProbabilityMap(img, nh, nw);
        long t0 = Tick();
        List<PointF[]> quads = SumoDetection.Postprocess(prob, nw, nh, o.DetThresh, o.BoxThresh, o.UnclipRatio);
        Tock("det.post", t0);
        trace?.Detections.Add((nh, nw, prob, quads));
        var output = new List<PointF[]>();
        float sx = (float)(w / (double)nw), sy = (float)(h / (double)nh);
        foreach (PointF[] q0 in quads)
        {
            var q = new PointF[4];
            for (int j = 0; j < 4; j++)
            {
                q[j] = new PointF(Math.Clamp(q0[j].X * sx, 0f, w - 1), Math.Clamp(q0[j].Y * sy, 0f, h - 1));
            }

            if (SumoDetection.Norm(q[0], q[1]) > 3 && SumoDetection.Norm(q[0], q[3]) > 3)
            {
                output.Add(q);
            }
        }

        return (output, nh, nw);
    }

    /// <summary><c>_detect(img)</c>: at the default scale, again larger for dense small print.</summary>
    internal List<PointF[]> Detect(BgrImage img, SumoTrace? trace = null)
    {
        SumoOcrOptions o = Options;
        int h = img.Height, w = img.Width;
        double scale = DetScale(h, w);
        (List<PointF[]> output, int nh, _) = DetectAt(img, scale, trace);
        if (o.Adaptive && o.AdaptiveMedH > 0 && output.Count >= 10 && o.MaxSide > 0 && o.AdaptiveMaxSide > o.MaxSide
            && Math.Max(h, w) > o.MaxSide * 1.25)
        {
            double s1 = nh / (double)h;
            double[] hs = output
                .Select(q => Math.Min((double)SumoDetection.Norm(q[0], q[1]), SumoDetection.Norm(q[0], q[3])) * s1)
                .Where(v => v >= 3.0)
                .ToArray();
            if (hs.Length >= 10 && Py.Median(hs) < o.AdaptiveMedH)
            {
                double s2 = Math.Min(1.0, o.AdaptiveMaxSide / (double)Math.Max(h, w));
                if (s2 > scale * 1.15)
                {
                    output = DetectAt(img, s2, trace).Quads;
                }
            }
        }

        return output;
    }

    // ---------------------------------------------------------------- recognition

    /// <summary><c>_crops(img, quads)</c>: the crops that exist (at least 2 wide) and their quads' indices.</summary>
    internal (List<BgrImage> Crops, List<int> Keep) Crops(BgrImage img, IReadOnlyList<PointF[]> quads)
    {
        long t0 = Tick();
        var all = new BgrImage?[quads.Count];
        Parallelism.For(quads.Count, (long)quads.Count * 200_000, (a, b) =>
        {
            for (int i = a; i < b; i++)
            {
                all[i] = SumoRecognition.CropLine(img, quads[i], Height);
            }
        });
        Tock("crops", t0);
        var crops = new List<BgrImage>();
        var keep = new List<int>();
        for (int i = 0; i < all.Length; i++)
        {
            if (all[i] is { Width: >= 2 } c)
            {
                crops.Add(c);
                keep.Add(i);
            }
        }

        return (crops, keep);
    }

    /// <summary>
    /// <c>recognize(model, decoder, crops, batch=1)</c>: each crop read alone, right-padded with
    /// zeros (in the model's input units) to a multiple of 8. The lines run as independent jobs.
    /// </summary>
    internal (string Text, double Mean, double Min)[] ReadCrops(IReadOnlyList<BgrImage> crops)
    {
        long t0 = Tick();
        var res = new (string, double, double)[crops.Count];
        Parallelism.Jobs(crops.Select(c => (double)c.Width).ToArray(), i => res[i] = Recognize(crops[i]));
        Tock("rec", t0);
        return res;
    }

    /// <summary>One crop (<see cref="Height"/> tall) → (text, mean, min character confidence).</summary>
    internal (string Text, double Mean, double Min) Recognize(BgrImage crop)
    {
        float[] probs = Probabilities(crop, out int steps, out int classes);
        // batch = 1: the crop fills ceil(w / 8) · 8 columns, so every step is valid.
        int wpad = (crop.Width + 7) / 8 * 8;
        int valid = Math.Min(steps, (int)Math.Ceiling((crop.Width + 7) / 8 * 8 * (steps / (double)wpad)));
        var r = _decoder.Decode(probs, steps, classes, valid);
        ArrayPool<float>.Shared.Return(probs);
        return r;
    }

    /// <summary>The recognizer's softmax for one crop, <c>T × C</c> row-major in a pooled array.</summary>
    internal float[] Probabilities(BgrImage crop, out int steps, out int classes)
    {
        int h = crop.Height, cw = crop.Width;
        int wpad = (cw + 7) / 8 * 8;
        int plane = h * wpad;
        float[] x = ArrayPool<float>.Shared.Rent(plane * 3);
        float[] lut = _recLut;
        byte[] px = crop.Pixels;
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < h; y++)
            {
                Span<float> row = x.AsSpan((c * plane) + (y * wpad), wpad);
                int s = (y * cw * 3) + c;
                for (int i = 0; i < cw; i++)
                {
                    row[i] = lut[px[s + (i * 3)]];
                }

                row[cw..].Clear(); // the padding is 0 after the affine map
            }
        }

        float[] probs = RunRecognizer(x, h, wpad, out steps, out classes);
        ArrayPool<float>.Shared.Return(x);
        return probs;
    }

    /// <summary>The recognizer on a float NCHW input <c>[1, 3, h, w]</c>; its softmax, <c>T × C</c> in a pooled array.</summary>
    internal float[] RunRecognizer(float[] x, int h, int w, out int steps, out int classes)
    {
        Action<string, string, double>? op = OperatorTimer;
        QValue o = _rec.Run(x, [1, 3, h, w], timing: op is null ? null : (k, name, ms) => op("rec", OperatorNames ? $"{k} {name}" : k, ms));
        float[] logical = o.ToLogicalFloats();
        o.Release();
        steps = o.Shape[1];
        classes = o.Shape[2];
        float[] probs = ArrayPool<float>.Shared.Rent(steps * classes);
        logical.AsSpan(0, steps * classes).CopyTo(probs);
        return probs;
    }

    // ---------------------------------------------------------------- orientation

    /// <summary><c>_sideways(quads)</c>: most elongated boxes are taller than wide.</summary>
    internal static bool Sideways(IReadOnlyList<PointF[]> quads)
    {
        int count = 0, tall = 0;
        const float Inv = (float)(1 / 1.5);
        foreach (PointF[] q in quads)
        {
            float wq = SumoDetection.Norm(q[0], q[1]), hq = SumoDetection.Norm(q[0], q[3]);
            if (hq > 0)
            {
                float r = wq / hq;
                if (r >= 1.5f || r <= Inv)
                {
                    count++;
                    tall += r < 1 ? 1 : 0;
                }
            }
        }

        return count >= 8 && tall / (double)count > 0.5;
    }

    /// <summary><c>_sample(quads)</c>: the indices of the largest boxes.</summary>
    internal int[] Sample(IReadOnlyList<PointF[]> quads) =>
        Enumerable.Range(0, quads.Count)
            .OrderBy(i => -(double)(SumoDetection.Norm(quads[i][0], quads[i][1]) * SumoDetection.Norm(quads[i][0], quads[i][3])))
            .Take(Options.OrientSample)
            .ToArray();

    /// <summary><c>_flip_better(crops)</c>: whether the crops read better turned by 180°.</summary>
    internal bool FlipBetter(IReadOnlyList<BgrImage> crops)
    {
        if (crops.Count == 0)
        {
            return false;
        }

        var a = ReadCrops(crops);
        var b = ReadCrops(crops.Select(c => c.Flip()).ToList());
        int wins = 0;
        for (int i = 0; i < a.Length; i++)
        {
            wins += b[i].Mean > a[i].Mean + 0.05 ? 1 : 0;
        }

        return wins > crops.Count / 2.0
            && PyDouble.Mean(b.Select(r => r.Mean).ToArray()) > PyDouble.Mean(a.Select(r => r.Mean).ToArray()) + 0.05;
    }

    /// <summary>
    /// <c>_rotate_quad(q, deg, h, w)</c>: the box after turning an h × w image clockwise by
    /// <paramref name="deg"/>, re-ordered top-left first (<c>_rotate_pts</c>, <c>_QUAD_ORDER</c>).
    /// </summary>
    internal static PointF[] RotateQuad(PointF[] q, int deg, int h, int w)
    {
        PointF R(PointF p) => deg switch
        {
            180 => new PointF(w - p.X, h - p.Y),
            90 => new PointF(h - p.Y, p.X),
            270 => new PointF(p.Y, w - p.X),
            _ => p,
        };
        int[]? order = deg switch
        {
            180 => [2, 3, 0, 1],
            90 => [3, 0, 1, 2],
            270 => [1, 2, 3, 0],
            _ => null,
        };
        return order is null ? q : [.. order.Select(i => R(q[i]))];
    }
}

/// <summary>What a run computed on the way, for the parity tests.</summary>
internal sealed class SumoTrace
{
    public List<(int Nh, int Nw, float[] Prob, List<PointF[]> Quads)> Detections { get; } = [];

    public int Rotation { get; set; }

    public List<PointF[]> Quads { get; set; } = [];

    public List<BgrImage> Crops { get; set; } = [];

    public List<int> Keep { get; set; } = [];

    public (string Text, double Mean, double Min)[] Results { get; set; } = [];
}
