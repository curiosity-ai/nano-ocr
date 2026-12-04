using System.Globalization;
using System.Text;
using NanoOcr.Imaging;
using NanoOcr.Pipeline;

namespace NanoOcr.Sumo;

/// <summary><c>sumoocr/rec.py</c>: the line crop and the greedy CTC decoder.</summary>
internal static class SumoRecognition
{
    /// <summary>
    /// <c>crop_line(img, quad, height)</c>: the quad rectified to a <paramref name="height"/>-pixel
    /// crop. A region that shrinks by more than 0.75 is first resized with <c>INTER_AREA</c> and
    /// warped linearly, otherwise warped cubically; tall crops (h / w ≥ 1.5) are turned a quarter
    /// counter-clockwise. Null for a degenerate quad. Float32 throughout, as numpy computes it.
    /// </summary>
    public static BgrImage? CropLine(BgrImage img, ReadOnlySpan<PointF> quad, int height)
    {
        float wq = Math.Max(SumoDetection.Norm(quad[0], quad[1]), SumoDetection.Norm(quad[2], quad[3]));
        float hq = Math.Max(SumoDetection.Norm(quad[0], quad[3]), SumoDetection.Norm(quad[1], quad[2]));
        if (wq < 2 || hq < 2)
        {
            return null;
        }

        bool vertical = hq / wq >= 1.5f;
        int W = img.Width, H = img.Height;
        float minX = quad[0].X, maxX = quad[0].X, minY = quad[0].Y, maxY = quad[0].Y;
        for (int j = 1; j < 4; j++)
        {
            minX = Math.Min(minX, quad[j].X);
            maxX = Math.Max(maxX, quad[j].X);
            minY = Math.Min(minY, quad[j].Y);
            maxY = Math.Max(maxY, quad[j].Y);
        }

        int x0 = Math.Max(0, (int)MathF.Floor(minX) - 1);
        int y0 = Math.Max(0, (int)MathF.Floor(minY) - 1);
        int x1 = Math.Min(W, (int)MathF.Ceiling(maxX) + 2);
        int y1 = Math.Min(H, (int)MathF.Ceiling(maxY) + 2);
        if (x1 - x0 < 2 || y1 - y0 < 2)
        {
            return null;
        }

        BgrImage region = img.Crop(x0, y0, x1, y1);
        Span<PointF> q = stackalloc PointF[4];
        for (int j = 0; j < 4; j++)
        {
            q[j] = new PointF(quad[j].X - x0, quad[j].Y - y0);
        }

        float f = height / (vertical ? wq : hq);
        int outW = Math.Max(1, (int)Py.Round(wq * f)), outH = Math.Max(1, (int)Py.Round(hq * f));
        bool linear = f < 0.75f;
        if (linear)
        {
            int rw = Math.Max(1, (int)Py.Round(region.Width * f)), rh = Math.Max(1, (int)Py.Round(region.Height * f));
            region = CvResize.Resize(region, rw, rh, Interpolation.Area);
            float sx = (float)(rw / (double)(x1 - x0)), sy = (float)(rh / (double)(y1 - y0));
            for (int j = 0; j < 4; j++)
            {
                q[j] = new PointF(q[j].X * sx, q[j].Y * sy);
            }
        }

        ReadOnlySpan<PointF> dst = [new(0, 0), new(outW, 0), new(outW, outH), new(0, outH)];
        double[] m = CvGeometry.PerspectiveTransform(q, dst);
        BgrImage crop = linear ? CvWarpPerspective.Linear(region, m, outW, outH) : CvWarpPerspective.Cubic(region, m, outW, outH);
        if (vertical)
        {
            crop = crop.Rot90();
        }

        if (crop.Height != height)
        {
            crop = CvResize.Resize(crop, Math.Max(1, (int)Py.Round(crop.Width * height / (double)crop.Height)), height, Interpolation.Linear);
        }

        return crop;
    }
}

/// <summary>
/// <c>CTCDecoder</c>: greedy CTC decoding with the space class's probability multiplied by
/// <see cref="SpaceBias"/> before the argmax, a letter's confidence counting its other case and a
/// space's counting the blank.
/// </summary>
internal sealed class CtcDecoder
{
    private readonly string[] _classes;
    private readonly int[]? _casePair;

    /// <summary>Builds the decoder over <paramref name="classes"/> (0 is the blank).</summary>
    public CtcDecoder(string[] classes, double spaceBias = 2.0, bool caseConf = true, bool spaceConf = true)
    {
        _classes = classes;
        SpaceBias = spaceBias;
        SpaceIndex = classes[^1] == " " ? classes.Length - 1 : Array.IndexOf(classes, " ");
        if (caseConf)
        {
            var pos = new Dictionary<string, int>(StringComparer.Ordinal);
            for (int i = 1; i < classes.Length; i++)
            {
                pos[classes[i]] = i; // the last occurrence wins, as in the dict comprehension
            }

            _casePair = new int[classes.Length];
            for (int i = 0; i < classes.Length; i++)
            {
                string ch = classes[i];
                string sw = i > 0 && Py.CodePoints(ch).Length == 1 ? SwapCase(ch) : ch;
                _casePair[i] = sw != ch && pos.TryGetValue(sw, out int p) ? p : -1;
            }
        }

        SpaceConf = spaceConf && SpaceIndex > 0;
    }

    /// <summary>The multiplier of the space's probability before the argmax.</summary>
    public double SpaceBias { get; }

    /// <summary>The space class, or −1.</summary>
    public int SpaceIndex { get; }

    /// <summary>Whether a space's confidence also counts the blank.</summary>
    public bool SpaceConf { get; }

    /// <summary>The other case of each class (−1 for none), for tests.</summary>
    internal int[]? CasePair => _casePair;

    /// <summary>
    /// Python's <c>str.swapcase</c> of one code point: an uppercase one lowered, a lowercase one
    /// raised. Python tests Unicode's Uppercase and Lowercase properties, which take in more than the
    /// letter categories (the Roman numerals Ⅰ-Ⅻ are uppercase), so a code point counts here as
    /// uppercase when it has a lowercase mapping and as lowercase when it has an uppercase one;
    /// titlecase letters (ǅ) are neither. .NET's invariant casing leaves out the Turkic dotless and
    /// dotted i and the long s, which Unicode's mappings include.
    /// </summary>
    private static string SwapCase(string ch)
    {
        int c = char.ConvertToUtf32(ch, 0);
        switch (c)
        {
            case 0x0131: return "I"; // ı
            case 0x017F: return "S"; // ſ
            case 0x0130: return "i\u0307"; // İ
        }

        if (CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.TitlecaseLetter)
        {
            return ch;
        }

        string lower = ch.ToLowerInvariant();
        return lower != ch ? lower : ch.ToUpperInvariant();
    }

    /// <summary>
    /// Decodes one sample: <paramref name="probs"/> is <c>T × C</c> softmax (row-major) and the
    /// first <paramref name="valid"/> steps count. Returns (text, mean, min character confidence).
    /// </summary>
    public (string Text, double Mean, double Min) Decode(ReadOnlySpan<float> probs, int steps, int classes, int valid)
    {
        int n = Math.Min(valid, steps);
        Span<int> idx = n <= 1024 ? stackalloc int[n] : new int[n];
        Span<float> pmax = n <= 1024 ? stackalloc float[n] : new float[n];
        float bias = (float)SpaceBias; // a Python float meeting a float32 array (NEP 50)
        bool biased = SpaceBias != 1.0 && SpaceIndex >= 0;
        for (int t = 0; t < n; t++)
        {
            ReadOnlySpan<float> row = probs.Slice(t * classes, classes);
            int k = System.Numerics.Tensors.TensorPrimitives.IndexOfMax(row);
            float p = row[k];
            if (biased)
            {
                float sp = row[SpaceIndex];
                if (sp * bias > p)
                {
                    k = SpaceIndex;
                    p = sp;
                }
            }

            if (_casePair is not null)
            {
                int pair = _casePair[k];
                p = Math.Min(1f, p + (pair >= 0 ? row[pair] : 0f));
            }

            if (SpaceConf && k == SpaceIndex)
            {
                p = Math.Min(1f, p + row[0]);
            }

            idx[t] = k;
            pmax[t] = p;
        }

        var sb = new StringBuilder();
        Span<float> sel = n <= 1024 ? stackalloc float[n] : new float[n];
        int count = 0;
        for (int t = 0; t < n; t++)
        {
            if (idx[t] != 0 && (t == 0 || idx[t] != idx[t - 1]))
            {
                sb.Append(_classes[idx[t]]);
                sel[count++] = pmax[t];
            }
        }

        if (count == 0)
        {
            return ("", 0.0, 0.0);
        }

        Span<float> ps = sel[..count];
        return (sb.ToString(), Py.Mean(ps), System.Numerics.Tensors.TensorPrimitives.Min(ps));
    }
}
