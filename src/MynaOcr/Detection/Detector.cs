using MynaOcr.Imaging;
using MynaOcr.Onnx;

namespace MynaOcr;

/// <summary>
/// Port of <c>detect.Detector</c>: text lines on a page image with LineNet2 (<c>det.onnx</c>). The page is read at
/// <see cref="Detect.DetLong"/> (long side) — larger, up to <see cref="Detect.DetLongMax"/>, when the lines found are
/// small — plus the large-type and light-on-dark passes (<c>_extra</c>). OpenVINO is not ported: the model runs through
/// <see cref="IModelSession"/>.
/// </summary>
public sealed class Detector
{
    private readonly IModelSession _sess;
    private (List<RawLine> Lines, double S) _base = ([], 1.0);

    /// <summary><c>Detector(onnx_path, threads)</c>: the model from <paramref name="provider"/>.</summary>
    public Detector(string onnxPath, ModelProvider provider)
    {
        _sess = provider.Open(onnxPath);
    }

    /// <summary>A detector over an existing session.</summary>
    public Detector(IModelSession session)
    {
        _sess = session;
    }

    /// <summary><c>_at(gray, long_side)</c>: the decoded lines at one scale, and the scale.</summary>
    private (List<RawLine> Lines, double S) At(GrayImage gray, int longSide)
    {
        var (x, s) = Detect.PageToInput(gray, longSide);
        Tensor input = Tensor.FromFloats(x.Data, 1, 1, x.Height, x.Width);
        Tensor[] outs = _sess.Run(null, new Dictionary<string, Tensor> { ["x"] = input });
        Tensor o = outs[0];
        int oh = o.Shape[2], ow = o.Shape[3];
        List<RawLine> lines = Detect.Decode(o.Floats[..(3 * oh * ow)], oh, ow);
        return (lines, s);
    }

    /// <summary>
    /// <c>_find(img, frac)</c>: the decoded lines of an image that is <paramref name="frac"/> of the page (long side),
    /// read at the scale the whole page would be, and larger when the lines found there are small.
    /// </summary>
    private (List<RawLine> Lines, double S) Find(GrayImage img, double frac)
    {
        var (lines, s) = At(img, (int)Math.Max(Detect.InputMultiple, NpDet.Round(Detect.DetLong * frac)));
        _base = (lines, s);
        if (lines.Count >= 8)
        {
            double med = MedianH(lines);
            if (med < Detect.SmallH)
            {
                int ls = (int)Math.Min(Detect.DetLongMax, Detect.DetLong * Detect.TargetH / Math.Max(med, 1.0)) / Detect.InputMultiple * Detect.InputMultiple;
                if (ls > Detect.DetLong)
                {
                    (lines, s) = At(img, (int)Math.Max(Detect.InputMultiple, NpDet.Round(ls * frac)));
                }
            }
        }

        return (lines, s);
    }

    /// <summary><c>float(_fmedian([H for _, H, _ in lines]))</c>: a float32 median when every H is float32, else float64.</summary>
    private static double MedianH(List<RawLine> lines)
    {
        if (lines.All(l => l.H.F32))
        {
            return Core.FastNp.Median(lines.Select(l => l.H.F).ToArray());
        }

        return Core.FastNp.Median(lines.Select(l => l.H.V).ToArray());
    }

    /// <summary><c>__call__(gray)</c>: the page's lines.</summary>
    public List<Line> Run(GrayImage gray)
    {
        var (lines, s) = Find(gray, 1.0);
        List<Line> outLines = ToLines(lines, s, gray.Height, gray.Width, 0, 0);
        if (Detect.DetExtra)
        {
            var (lb, sb) = _base;
            if (s > sb * 1.01)
            {
                List<Line> big = [.. ToLines(lb, sb, gray.Height, gray.Width, 0, 0).Where(ln => ln.H * sb >= Detect.BigH)];
                if (big.Count > 0)
                {
                    outLines = [.. outLines.Where(ln => !big.Any(b => Over(ln.Box, b.Box))), .. big];
                }
            }

            outLines = Extra(gray, outLines, sb);
        }

        return outLines;
    }

    /// <summary>
    /// The overlap test of <c>__call__</c>'s <c>hit</c> and <c>_extra</c>'s <c>over</c>: the boxes intersect by at least
    /// 30% of the smaller (at least 1 px²), in float32.
    /// </summary>
    private static bool Over(float[] a, float[] e)
    {
        float iw = MathF.Min(a[2], e[2]) - MathF.Max(a[0], e[0]);
        float ih = MathF.Min(a[3], e[3]) - MathF.Max(a[1], e[1]);
        float aa = (a[2] - a[0]) * (a[3] - a[1]), ae = (e[2] - e[0]) * (e[3] - e[1]);
        return iw > 0 && ih > 0 && iw * ih >= 0.3f * MathF.Max(MathF.Min(aa, ae), 1.0f);
    }

    /// <summary>
    /// <c>_extra(gray, base, s)</c>: lines the page-scale pass misses — very large type (a pass at half scale on pages
    /// with few lines and unexplained ink) and light type on dark ground (a pass on the inverted page).
    /// </summary>
    private List<Line> Extra(GrayImage gray, List<Line> baseLines, double s)
    {
        List<float[]> boxes = [.. baseLines.Select(l => l.Box)];

        bool Free(float[] b)
        {
            float ab = MathF.Max((b[2] - b[0]) * (b[3] - b[1]), 1.0f);
            foreach (float[] e in boxes)
            {
                float iw = MathF.Min(b[2], e[2]) - MathF.Max(b[0], e[0]);
                float ih = MathF.Min(b[3], e[3]) - MathF.Max(b[1], e[1]);
                if (iw > 0 && ih > 0 && iw * ih >= 0.3f * MathF.Min(ab, MathF.Max((e[2] - e[0]) * (e[3] - e[1]), 1.0f))) return false;
            }

            return true;
        }

        var add = new List<Line>();
        if (baseLines.Count < Detect.BigMaxLines && UnexplainedInk(gray, baseLines))
        {
            var (l2, s2) = At(gray, Math.Max(Detect.InputMultiple, Detect.DetLong / 2));
            foreach (Line ln in ToLines(l2, s2, gray.Height, gray.Width, 0, 0))
            {
                if (ln.H * s >= Detect.BigH)
                {
                    baseLines = [.. baseLines.Where(b => !(Over(b.Box, ln.Box) && b.H < 0.6 * ln.H))];
                    boxes = [.. baseLines.Select(b => b.Box), .. add.Select(a => a.Box)];
                    if (Free(ln.Box))
                    {
                        add.Add(ln);
                        boxes.Add(ln.Box);
                    }
                }
            }
        }

        GrayImage small = Subsample8(gray);
        int nSmall = small.Width * small.Height;
        if (nSmall > 0 && CountBelow(small.Pixels.AsSpan(0, nSmall), 110) / (double)nSmall >= Detect.DarkShare)
        {
            double Ground(float[] b)
            {
                int b0 = (int)b[0], b1 = (int)b[1], b2 = (int)b[2], b3 = (int)b[3];
                var (ya, yb) = Detect.SliceBounds(Math.Max(0, b1), Math.Max(b1 + 1, b3), gray.Height);
                var (xa, xb) = Detect.SliceBounds(Math.Max(0, b0), Math.Max(b0 + 1, b2), gray.Width);
                if (ya >= yb || xa >= xb) return 255.0;
                var reg = new long[(yb - ya) * (xb - xa)];
                int k = 0;
                for (int y = ya; y < yb; y++)
                {
                    for (int x = xa; x < xb; x++) reg[k++] = gray.Pixels[(y * gray.Width) + x];
                }

                return Core.FastNp.Median(reg);
            }

            var inv = new GrayImage(gray.Width, gray.Height);
            for (int i = 0; i < gray.Width * gray.Height; i++) inv.Pixels[i] = (byte)(255 - gray.Pixels[i]);
            var (l3, s3) = Find(inv, 1.0);
            List<Line> light = [.. ToLines(l3, s3, gray.Height, gray.Width, 0, 0).Where(ln => Ground(ln.Box) < 128)];
            if (light.Count > 0)
            {
                baseLines = [.. baseLines.Where(ln => !(Ground(ln.Box) < 128 && light.Any(L => Over(ln.Box, L.Box))))];
                boxes = [.. baseLines.Select(l => l.Box), .. add.Select(l => l.Box)];
                foreach (Line ln in light)
                {
                    if (Free(ln.Box))
                    {
                        add.Add(ln);
                        boxes.Add(ln.Box);
                    }
                }
            }
        }

        return [.. baseLines, .. add];
    }

    private static int CountBelow(ReadOnlySpan<byte> px, int t)
    {
        int c = 0;
        foreach (byte v in px) c += v < t ? 1 : 0;
        return c;
    }

    /// <summary><c>gray[::8, ::8]</c>.</summary>
    private static GrayImage Subsample8(GrayImage gray)
    {
        int w = (gray.Width + 7) / 8, h = (gray.Height + 7) / 8;
        var s = new GrayImage(w, h);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++) s.Pixels[(y * w) + x] = gray.Pixels[(y * 8 * gray.Width) + (x * 8)];
        }

        return s;
    }

    /// <summary>
    /// <c>_unexplained_ink(gray, lines)</c>: on an 8×-reduced page, dark ink outside every line box is at least 0.5% of
    /// the page and 25% of all ink.
    /// </summary>
    private static bool UnexplainedInk(GrayImage gray, List<Line> lines)
    {
        GrayImage sm = Subsample8(gray);
        int n = sm.Width * sm.Height;
        if (n == 0) return false;
        var vals = new long[n];
        for (int i = 0; i < n; i++) vals[i] = sm.Pixels[i];
        int bg = (int)Core.FastNp.Median(vals);
        int thr = Math.Min(160, bg - 60);
        if (thr <= 0) return false;
        int nInk = 0;
        foreach (byte v in sm.Pixels.AsSpan(0, n)) nInk += v < thr ? 1 : 0;
        if (nInk == 0) return false;
        var cov = new bool[n];
        foreach (Line ln in lines)
        {
            int b0 = (int)(ln.Box[0] / 8f), b1 = (int)(ln.Box[1] / 8f), b2 = (int)(ln.Box[2] / 8f), b3 = (int)(ln.Box[3] / 8f);
            var (ya, yb) = Detect.SliceBounds(Math.Max(0, b1), b3 + 1, sm.Height);
            var (xa, xb) = Detect.SliceBounds(Math.Max(0, b0), b2 + 1, sm.Width);
            for (int y = ya; y < yb; y++)
            {
                cov.AsSpan((y * sm.Width) + xa, xb - xa).Fill(true);
            }
        }

        int un = 0;
        for (int i = 0; i < n; i++) un += sm.Pixels[i] < thr && !cov[i] ? 1 : 0;
        return un >= 0.005 * n && un >= 0.25 * nInk;
    }

    /// <summary>
    /// <c>region(gray, box)</c>: lines inside box (x0, y0, x1, y1) of the page, found at the scale the whole page would be
    /// read at; page coordinates.
    /// </summary>
    public List<Line> Region(GrayImage gray, ReadOnlySpan<double> box)
    {
        int h = gray.Height, w = gray.Width;
        int x0 = Math.Max(0, (int)box[0]), y0 = Math.Max(0, (int)box[1]);
        int x1 = Math.Min(w, (int)Math.Ceiling(box[2])), y1 = Math.Min(h, (int)Math.Ceiling(box[3]));
        if (x1 - x0 < 8 || y1 - y0 < 8) return [];
        var crop = new GrayImage(x1 - x0, y1 - y0);
        for (int y = y0; y < y1; y++) gray.Pixels.AsSpan((y * w) + x0, x1 - x0).CopyTo(crop.Pixels.AsSpan((y - y0) * crop.Width));
        var (lines, s) = Find(crop, Math.Max(y1 - y0, x1 - x0) / (double)Math.Max(h, w));
        return ToLines(lines, s, h, w, x0, y0);
    }

    /// <summary><c>_lines(lines, s, shape, ox, oy)</c>: decoded lines to page lines (scaled, offset, clipped, boxed; tiny ones dropped).</summary>
    private static List<Line> ToLines(List<RawLine> lines, double s, int h, int w, int ox, int oy)
    {
        var result = new List<Line>();
        float sf = (float)s;
        foreach (RawLine raw in lines)
        {
            float[] c = new float[raw.C.Length];
            for (int i = 0; i < c.Length; i++) c[i] = raw.C[i] / sf;
            if (ox != 0 || oy != 0)
            {
                for (int i = 0; i < c.Length; i += 2)
                {
                    c[i] += ox;
                    c[i + 1] += oy;
                }
            }

            double hh = raw.H.F32 ? (double)(raw.H.F / sf) : raw.H.V / s;
            for (int i = 0; i < c.Length; i += 2) c[i] = Detect.Clip(c[i], 0, w);
            float[] b = Detect.LineBox(c, hh);
            b = [Detect.Clip(b[0], 0, w), Detect.Clip(b[1], 0, h), Detect.Clip(b[2], 0, w), Detect.Clip(b[3], 0, h)];
            if (b[2] - b[0] < 2 || b[3] - b[1] < 2) continue;
            result.Add(new Line(c, hh, raw.Score.V, b));
        }

        return result;
    }
}
