using MynaOcr.Core;
using MynaOcr.Imaging;

namespace MynaOcr;

/// <summary>
/// A detected text line (Python: <c>detect.Line</c>): centre polyline (page pixels, x, y pairs left to right,
/// float32), body height <see cref="H"/> and <see cref="Score"/> (Python floats), axis-aligned band box (float32 [4]).
/// </summary>
public sealed class Line(float[] centre, double h, double score, float[] box)
{
    /// <summary><c>centre</c>: <c>[n, 2]</c> float32, flattened.</summary>
    public float[] Centre { get; set; } = centre;

    /// <summary><c>H</c>: body height, page pixels.</summary>
    public double H { get; set; } = h;

    /// <summary><c>score</c>.</summary>
    public double Score { get; set; } = score;

    /// <summary><c>box</c>: [x0, y0, x1, y1] float32.</summary>
    public float[] Box { get; set; } = box;

    /// <summary>Points in <see cref="Centre"/>.</summary>
    public int Points => Centre.Length / 2;
}

/// <summary>
/// A number of <c>detect.py</c>'s that is a Python float or a numpy float32 depending on its history (a line's H and
/// score are Python floats from <c>decode</c> and become float32 when <c>_join</c> merges lines, NEP 50 deciding how
/// every later operation rounds). <see cref="V"/> holds the value exactly either way.
/// </summary>
internal readonly record struct PyNum(double V, bool F32)
{
    public float F => (float)V;
}

/// <summary>A decoded line before scaling to the page: (centre at the detector's scale, H, score).</summary>
internal sealed record RawLine(float[] C, PyNum H, PyNum Score);

/// <summary>
/// Port of <c>detect.py</c>'s module functions and constants: the detector's input (<c>page_to_input</c>), output
/// decoding (<c>decode</c>, <c>_join</c>), the page background (<c>page_bg</c>) and the column cuts
/// (<c>split_gutters</c>, <c>split_aligned</c>, <c>split_channels</c>). The native <c>detdec.c</c> is not ported; this is
/// the NumPy path, which it reproduces.
/// </summary>
public static class Detect
{
    public const int OutStride = 2;
    public const int InputMultiple = 32;
    public const double EndShrink = 0.15;
    public const int HPct = 60;
    public const int DetLong = 1024;
    public const int DetLongMax = 2048;
    public const double SmallH = 9.0;
    public const double TargetH = 16.0;
    public const double DetHyst = 0.3;
    public const bool DetExtra = true;
    public const int BigMaxLines = 60;
    public const double BigH = 2.0 * TargetH;
    public const double DarkShare = 0.15;
    public const double GutterGap = 0.5;
    public const double GutterShare = 0.8;
    public const int GutterLines = 6;
    public const int GutterMinLine = 12;
    public const int GutterMinCol = 6;
    public const double GutterMaxW = 0.2;
    public const int AlignEdges = 3;
    public const double AlignTol = 1.0;
    public const int AlignWin = 20;
    public const double ChanWin = 3.0;
    public const double ChanGap = 0.6;
    public const double ChanSide = 12;
    public const int ChanMinLines = 200;

    private static readonly Lock BgGate = new();
    private static (GrayImage Key, int Bg)? _bgCache;

    /// <summary><c>page_bg(gray)</c>: <c>int(np.median(gray))</c> from the 256-bin histogram, cached for the last image.</summary>
    public static int PageBg(GrayImage gray)
    {
        lock (BgGate)
        {
            if (_bgCache is { } c && ReferenceEquals(c.Key, gray)) return c.Bg;
        }

        int n = gray.Width * gray.Height;
        Span<long> h = stackalloc long[256];
        h.Clear();
        foreach (byte v in gray.Pixels.AsSpan(0, n)) h[v]++;
        long cum = 0;
        int lo = -1, hi = -1;
        long tlo = ((n - 1) / 2) + 1, thi = (n / 2) + 1;
        for (int i = 0; i < 256; i++)
        {
            cum += h[i];
            if (lo < 0 && cum >= tlo) lo = i;
            if (hi < 0 && cum >= thi) hi = i;
        }

        lo = lo < 0 ? 256 : lo;
        hi = hi < 0 ? 256 : hi;
        int bg = (int)((lo + hi) / 2.0);
        lock (BgGate)
        {
            _bgCache = (gray, bg);
        }

        return bg;
    }

    /// <summary>
    /// <c>page_to_input(gray, long_side)</c>: (the float32 ink map <c>1 − gray/255</c> of the page scaled so its long side
    /// is <paramref name="longSide"/>, zero-padded to multiples of 32, as <c>[ph, pw]</c>; the scale).
    /// </summary>
    public static (FloatImage X, double Scale) PageToInput(GrayImage gray, int longSide)
    {
        int h = gray.Height, w = gray.Width;
        double scale = longSide / (double)Math.Max(h, w);
        int nh = (int)Math.Max(1, NpDet.Round(h * scale)), nw = (int)Math.Max(1, NpDet.Round(w * scale));
        if (nh != h || nw != w)
        {
            gray = Cv.Resize(gray, nw, nh, scale < 1 ? Interpolation.Area : Interpolation.Linear);
        }

        int ph = (int)Math.Ceiling(nh / (double)InputMultiple) * InputMultiple;
        int pw = (int)Math.Ceiling(nw / (double)InputMultiple) * InputMultiple;
        var x = new FloatImage(pw, ph);
        for (int y = 0; y < nh; y++)
        {
            for (int i = 0; i < nw; i++)
            {
                x.Data[(y * pw) + i] = 1.0f - (gray.Pixels[(y * nw) + i] / 255.0f);
            }
        }

        return (x, scale);
    }

    /// <summary>
    /// <c>decode(out, thresh=0.5, min_area=3, join=True)</c>: the detector's <c>[3, h, w]</c> output (logit, centre
    /// offset, log height) → lines (centre at the detector's scale, H, score). Components of the thresholded map (with
    /// per-row hysteresis down to <see cref="DetHyst"/>), their height the 60th percentile of the point heights, the
    /// centre line the per-bin medians of the points, median-of-three smoothed, extended at both ends.
    /// </summary>
    internal static List<RawLine> Decode(ReadOnlySpan<float> output, int oh, int ow, double thresh = 0.5, int minArea = 3, bool join = true)
    {
        int n = oh * ow;
        ReadOnlySpan<float> o0 = output[..n], o1 = output.Slice(n, n), o2 = output.Slice(2 * n, n);
        var prob = new float[n];
        for (int i = 0; i < n; i++) prob[i] = 1.0f / (1.0f + NpDet.ExpF(-o0[i]));
        float th = (float)thresh, hy = (float)DetHyst;
        var mask = new byte[n];
        for (int i = 0; i < n; i++) mask[i] = prob[i] > th ? (byte)1 : (byte)0;
        if (DetHyst > 0)
        {
            // A run of prob > DET_HYST along a row that holds a seed pixel becomes mask.
            for (int y = 0; y < oh; y++)
            {
                int row = y * ow;
                for (int x = 0; x < ow;)
                {
                    if (!(prob[row + x] > hy))
                    {
                        x++;
                        continue;
                    }

                    int e = x;
                    bool seeded = false;
                    while (e < ow && prob[row + e] > hy)
                    {
                        seeded |= mask[row + e] != 0;
                        e++;
                    }

                    if (seeded)
                    {
                        for (int k = x; k < e; k++) mask[row + k] = 1;
                    }

                    x = e;
                }
            }
        }

        ConnectedComponents.Result cc = ConnectedComponents.WithStats(mask, ow, oh, 4);
        if (cc.Count <= 1) return [];
        int labels = cc.Count;

        // Points grouped by label, raster order within each (np.nonzero + stable argsort).
        var count = new int[labels];
        foreach (int l in cc.Labels) count[l]++;
        var start = new int[labels + 1];
        for (int l = 1; l < labels; l++) start[l + 1] = start[l] + count[l];
        var pts = new int[start[labels]];
        var fill = (int[])start.Clone();
        for (int i = 0; i < n; i++)
        {
            int l = cc.Labels[i];
            if (l != 0) pts[fill[l]++] = i;
        }

        var lines = new List<RawLine>();
        const float Q = 60f / 100f;   // np.true_divide(H_PCT, np.float32(100))
        for (int l = 1; l < labels; l++)
        {
            int cnt = count[l];
            if (cnt < minArea) continue;
            ReadOnlySpan<int> p = pts.AsSpan(start[l], cnt);
            var hh = new float[cnt];
            var px = new double[cnt];
            var cy = new double[cnt];
            var sc = new float[cnt];
            for (int k = 0; k < cnt; k++)
            {
                int i = p[k], yy = i / ow, xx = i % ow;
                hh[k] = NpDet.ExpF(o2[i]);
                float off = o1[i] * hh[k];
                cy[k] = ((yy + 0.5) * OutStride) + off;
                px[k] = (xx + 0.5) * OutStride;
                sc[k] = prob[i];
            }

            // The height: _pct_sorted over the sorted point heights, in float32.
            float[] hs = (float[])hh.Clone();
            Array.Sort(hs);
            float vi = (cnt - 1) * Q;
            float prev = MathF.Floor(vi);
            float gamma = vi - prev;
            int pi = (int)prev, ni = Math.Min(pi + 1, cnt - 1);
            float a = hs[pi], b = hs[ni];
            float d = b - a;
            float h32 = gamma >= 0.5f ? b - (d * (1f - gamma)) : a + (d * gamma);
            float score = MynaOcr.Pipeline.Py.Mean(sc);

            double x0 = double.PositiveInfinity, x1 = double.NegativeInfinity;
            foreach (double v in px)
            {
                x0 = Math.Min(x0, v);
                x1 = Math.Max(x1, v);
            }

            double hf = h32;
            double step = Math.Max(OutStride * 2.0, 0.5 * hf);
            long nb = Math.Max(1, (long)Math.Round((x1 - x0) / step, MidpointRounding.ToEven));
            float den = (float)Math.Max(x1 - x0, 1e-3);
            float nbf = nb;
            var bin = new long[cnt];
            for (int k = 0; k < cnt; k++) bin[k] = Math.Min((long)((px[k] - x0) / den * nbf), nb - 1);

            // Per-bin medians of x and of y (bins in increasing order).
            var order = Enumerable.Range(0, cnt).OrderBy(k => bin[k]).ToArray();
            var pmed = new List<(float X, float Y)>();
            for (int r = 0; r < cnt;)
            {
                int e = r;
                while (e < cnt && bin[order[e]] == bin[order[r]]) e++;
                int rc = e - r;
                var xs = new double[rc];
                var ys = new double[rc];
                for (int k = 0; k < rc; k++)
                {
                    xs[k] = px[order[r + k]];
                    ys[k] = cy[order[r + k]];
                }

                Array.Sort(xs);
                Array.Sort(ys);
                int lo = (rc - 1) / 2, hi = rc / 2;
                pmed.Add(((float)(0.5 * (xs[lo] + xs[hi])), (float)(0.5 * (ys[lo] + ys[hi]))));
                r = e;
            }

            int m = pmed.Count;
            var py = new float[m];
            for (int k = 0; k < m; k++) py[k] = pmed[k].Y;
            if (m >= 3)
            {
                for (int k = 1; k < m - 1; k++)
                {
                    float a1 = pmed[k - 1].Y, b1 = pmed[k].Y, c1 = pmed[k + 1].Y;
                    py[k] = MathF.Max(MathF.Min(a1, b1), MathF.Min(MathF.Max(a1, b1), c1));
                }
            }

            double ext = (EndShrink * hf) + (OutStride / 2.0);
            var c = new float[(m + 2) * 2];
            c[0] = (float)(x0 - ext);
            c[1] = py[0];
            for (int k = 0; k < m; k++)
            {
                c[(k + 1) * 2] = pmed[k].X;
                c[((k + 1) * 2) + 1] = py[k];
            }

            c[(m + 1) * 2] = (float)(x1 + ext);
            c[((m + 1) * 2) + 1] = py[m - 1];
            lines.Add(new RawLine(c, new PyNum(h32, false), new PyNum(score, false)));
        }

        return join ? Join(lines) : lines;
    }

    /// <summary>
    /// <c>_join(lines, gap=1.0, dy=0.3, dh=0.35)</c>: lines that continue each other (start within a line height of the
    /// end, at the same height and size) are concatenated, left to right; H and score become width-weighted float32.
    /// </summary>
    internal static List<RawLine> Join(List<RawLine> input, double gap = 1.0, double dy = 0.3, double dh = 0.35)
    {
        List<RawLine> lines = [.. input.OrderBy(t => t.C[0])];
        int n = lines.Count;
        var used = new bool[n];
        var sx = new float[n];
        var sxf = new double[n];
        var sy = new float[n];
        var hl = new PyNum[n];
        for (int j = 0; j < n; j++)
        {
            sx[j] = lines[j].C[0];
            sxf[j] = sx[j];
            sy[j] = lines[j].C[1];
            hl[j] = lines[j].H;
        }

        var hmaxFrom = new double[n + 1];
        for (int j = n - 1; j >= 0; j--) hmaxFrom[j] = Math.Max(hmaxFrom[j + 1], hl[j].V);
        float g32 = (float)gap;
        var outLines = new List<RawLine>();
        for (int i = 0; i < n; i++)
        {
            if (used[i]) continue;
            used[i] = true;
            float[] c = lines[i].C;
            PyNum h = lines[i].H, sc = lines[i].Score;
            while (true)
            {
                (float G, int J)? best = null;
                float ex = c[^2], ey = c[^1];
                double exf = ex, hf = h.V;
                for (int j = i + 1; j < n; j++)
                {
                    if (sxf[j] - exf > (gap * Math.Max(hf, hmaxFrom[j]) * (1 + 1e-6)) + 1e-6) break;
                    if (used[j]) continue;
                    PyNum h2 = hl[j];
                    float g = sx[j] - ex;
                    PyNum hm = PyMax(h, h2);
                    if (g > MulF(gap, hm)) continue;
                    if (g < MulF(-0.5, hm)) continue;
                    if (GreaterAbsDiff(h2, h, dh, hm)) continue;
                    if (MathF.Abs(sy[j] - ey) > MulF(dy, hm)) continue;
                    if (best is null || g < best.Value.G) best = (g, j);
                }

                if (best is null) break;
                int jb = best.Value.J;
                used[jb] = true;
                RawLine l2 = lines[jb];
                float[] c2 = l2.C;
                float w1 = c[^2] - c[0], w2 = c2[^2] - c2[0];
                float sum = w1 + w2;
                float div = 1e-3f > sum ? 1e-3f : sum;
                h = new PyNum(((h.F * w1) + (l2.H.F * w2)) / div, true);
                sc = new PyNum(((sc.F * w1) + (l2.Score.F * w2)) / div, true);
                c = [.. c, .. c2];
            }

            outLines.Add(new RawLine(c, h, sc));
        }

        return outLines;
    }

    /// <summary>Python's <c>max(a, b)</c> on a Python float / numpy float32 pair (b replaces a only when b &gt; a, compared NEP 50's way).</summary>
    private static PyNum PyMax(PyNum a, PyNum b) => Greater(b, a) ? b : a;

    private static bool Greater(PyNum x, PyNum y) => x.F32 || y.F32 ? x.F > y.F : x.V > y.V;

    /// <summary><c>k * hm</c> as the float32 a float32 line value is compared with (a Python float result is narrowed for the comparison).</summary>
    private static float MulF(double k, PyNum hm) => hm.F32 ? (float)k * hm.F : (float)(k * hm.V);

    /// <summary><c>abs(H2 - H) &gt; dh * hm</c> with NEP 50's types (H2 a Python float).</summary>
    private static bool GreaterAbsDiff(PyNum h2, PyNum h, double dh, PyNum hm)
    {
        bool lf = h.F32 || h2.F32, rf = hm.F32;
        if (!lf && !rf) return Math.Abs(h2.V - h.V) > dh * hm.V;
        float l = lf ? MathF.Abs(h2.F - h.F) : (float)Math.Abs(h2.V - h.V);
        float r = rf ? (float)dh * hm.F : (float)(dh * hm.V);
        if (!lf)
        {
            // A Python float compared with a float32: the Python float is narrowed.
            return (float)Math.Abs(h2.V - h.V) > r;
        }

        return l > r;
    }

    /// <summary><c>line_box(c, H)</c>: the axis-aligned box of a line's band.</summary>
    public static float[] LineBox(ReadOnlySpan<float> c, double h)
    {
        float minX = float.PositiveInfinity, maxX = float.NegativeInfinity, minY = float.PositiveInfinity, maxY = float.NegativeInfinity;
        for (int i = 0; i < c.Length; i += 2)
        {
            minX = MinNp(minX, c[i]);
            maxX = MaxNp(maxX, c[i]);
            minY = MinNp(minY, c[i + 1]);
            maxY = MaxNp(maxY, c[i + 1]);
        }

        float half = (float)(h / 2);
        return [minX, minY - half, maxX, maxY + half];
    }

    private static float MinNp(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Min(a, b);

    private static float MaxNp(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Max(a, b);

    /// <summary><c>np.clip</c> of a float32 to [lo, hi].</summary>
    internal static float Clip(float v, float lo, float hi) => v < lo ? lo : v > hi ? hi : v;

    // ------------------------------------------------------------------------------------------ column gutters

    /// <summary><c>_LazyInk</c>: <c>gray &lt; min(160, bg − 40)</c> (dark text) or <c>gray &gt; max(95, bg + 40)</c> (light text).</summary>
    private readonly struct LazyInk(GrayImage g, int bg)
    {
        private readonly bool _dark = bg >= 128;
        private readonly int _t = bg >= 128 ? Math.Min(160, bg - 40) : Math.Max(95, bg + 40);

        public bool At(int x, int y)
        {
            byte v = g.Pixels[(y * g.Width) + x];
            return _dark ? v < _t : v > _t;
        }

        /// <summary><c>ink[y0:y1, x0:x1].any(0)</c> (Python slice clamping).</summary>
        public bool[] AnyColumns(int y0, int y1, int x0, int x1)
        {
            (y0, y1) = SliceBounds(y0, y1, g.Height);
            (x0, x1) = SliceBounds(x0, x1, g.Width);
            var r = new bool[Math.Max(0, x1 - x0)];
            for (int y = y0; y < y1; y++)
            {
                for (int x = x0; x < x1; x++)
                {
                    if (!r[x - x0] && At(x, y)) r[x - x0] = true;
                }
            }

            return r;
        }
    }

    /// <summary>Python's slice bounds <c>[a:b]</c> on a length-n axis (both non-negative here or clamped as Python does).</summary>
    internal static (int A, int B) SliceBounds(int a, int b, int n)
    {
        a = a < 0 ? Math.Max(0, n + a) : Math.Min(a, n);
        b = b < 0 ? Math.Max(0, n + b) : Math.Min(b, n);
        return (a, Math.Max(a, b));
    }

    /// <summary><c>_blank_runs(ink_cols, min_w)</c>: the blank columns lying in a blank run at least min_w wide.</summary>
    internal static bool[] BlankRuns(ReadOnlySpan<bool> ink, int minW)
    {
        var r = new bool[ink.Length];
        for (int i = 0; i < ink.Length;)
        {
            if (ink[i])
            {
                i++;
                continue;
            }

            int j = i;
            while (j < ink.Length && !ink[j]) j++;
            if (j - i >= minW) r.AsSpan(i, j - i).Fill(true);
            i = j;
        }

        return r;
    }

    private static int Sum(ReadOnlySpan<bool> a)
    {
        int s = 0;
        foreach (bool b in a) s += b ? 1 : 0;
        return s;
    }

    private static bool Any(ReadOnlySpan<bool> a, int from, int to)
    {
        (from, to) = SliceBounds(from, to, a.Length);
        for (int i = from; i < to; i++)
        {
            if (a[i]) return true;
        }

        return false;
    }

    /// <summary><c>float(_fmedian(c[:, 1]))</c>: the float32 median of a centre line's y.</summary>
    private static double MedianY(float[] c)
    {
        var ys = new float[c.Length / 2];
        for (int i = 0; i < ys.Length; i++) ys[i] = c[(2 * i) + 1];
        return FastNp.Median(ys);
    }

    /// <summary><c>int(max(0, v))</c> / <c>int(min(n, v))</c> of a float32 box value.</summary>
    private static int IntMax0(float v) => (int)MathF.Max(0f, v);

    private static int IntMinN(int n, float v) => (int)(v < n ? v : n);

    /// <summary><c>_cut(ln, a, b)</c>: the part of a line between x = a and x = b (its centre clipped, y interpolated at the ends).</summary>
    public static Line Cut(Line ln, double a, double b)
    {
        int m = ln.Points;
        var xs = new double[m];
        var ys = new double[m];
        for (int i = 0; i < m; i++)
        {
            xs[i] = ln.Centre[2 * i];
            ys[i] = ln.Centre[(2 * i) + 1];
        }

        int g = 0;
        double ya = NpDet.Interp(a, xs, ys, ref g, []);
        g = 0;
        double yb = NpDet.Interp(b, xs, ys, ref g, []);
        float af = (float)a, bf = (float)b;
        var keep = new List<float> { af, (float)ya };
        for (int i = 0; i < m; i++)
        {
            float x = ln.Centre[2 * i];
            if (af < x && x < bf)
            {
                keep.Add(x);
                keep.Add(ln.Centre[(2 * i) + 1]);
            }
        }

        keep.Add(bf);
        keep.Add((float)yb);
        return new Line([.. keep], ln.H, ln.Score, [af, ln.Box[1], bf, ln.Box[3]]);
    }

    /// <summary><c>inked_between(m, p, q)</c>: whether a line (its split mask) has ink between x = p and x = q.</summary>
    private static bool InkedBetween(int x0, bool[] inked, double p, double q) =>
        Any(inked, Math.Max(0, (int)p - x0), Math.Max(0, (int)q - x0));

    /// <summary>
    /// <c>split_gutters(gray, lines)</c>: cut detected lines at column gutters — x ranges blank in most of the lines over
    /// them (at least <see cref="GutterLines"/>), each blank there for at least <see cref="GutterGap"/> line heights.
    /// </summary>
    public static List<Line> SplitGutters(GrayImage gray, List<Line> lines)
    {
        if (lines.Count < GutterLines) return lines;
        int hImg = gray.Height, w = gray.Width;
        var ink = new LazyInk(gray, PageBg(gray));
        var span = new int[w];
        var gap = new int[w];
        var masks = new List<(int X0, int X1, bool[] G, bool[] Inked)?>();
        foreach (Line ln in lines)
        {
            float[] c = ln.Centre;
            bool flat = Math.Abs((double)(c[^1] - c[1])) < 0.5 * ln.H;
            int x0 = IntMax0(ln.Box[0]), x1 = IntMinN(w, ln.Box[2]);
            if (!flat || x1 - x0 < GutterMinLine * ln.H)
            {
                masks.Add(null);
                continue;
            }

            double cy = MedianY(c);
            int y0 = (int)Math.Max(0, cy - (0.35 * ln.H)), y1 = (int)Math.Min(hImg, cy + (0.35 * ln.H) + 1);
            bool[] inked = ink.AnyColumns(y0, y1, x0, x1);
            if (Sum(inked) < 2 * ln.H)
            {
                masks.Add(null);
                continue;
            }

            bool[] g = BlankRuns(inked, Math.Max(2, (int)(GutterGap * ln.H)));
            masks.Add((x0, x1, g, inked));
            for (int x = x0; x < x1; x++)
            {
                span[x]++;
                gap[x] += g[x - x0] ? 1 : 0;
            }
        }

        var gut = new bool[w];
        for (int x = 0; x < w; x++) gut[x] = span[x] >= GutterLines && gap[x] >= GutterShare * Math.Max(span[x], 1);
        gut.AsSpan(0, Math.Min(w, (int)(0.15 * w))).Clear();
        int from = Math.Min(w, (int)(0.85 * w));
        gut.AsSpan(from).Clear();
        if (!gut.Contains(true)) return lines;
        var runs = new List<(int, int)>();
        for (int i = 0; i < w;)
        {
            if (gut[i])
            {
                int j = i;
                while (j < w && gut[j]) j++;
                if (j - i <= GutterMaxW * w) runs.Add((i, j));
                i = j;
            }
            else
            {
                i++;
            }
        }

        var outLines = new List<Line>();
        for (int k = 0; k < lines.Count; k++)
        {
            Line ln = lines[k];
            if (masks[k] is not { } m)
            {
                outLines.Add(ln);
                continue;
            }

            var (x0, x1, g, inked) = m;
            var pieces = new List<(double, double)>();
            double a = ln.Box[0];
            foreach (var (r0, r1) in runs)
            {
                int mid = (r0 + r1) / 2;
                if (x0 + (GutterMinCol * ln.H) < mid && mid < x1 - (GutterMinCol * ln.H) && g[mid - x0] && mid - a >= GutterMinCol * ln.H)
                {
                    int l = mid - x0, r = mid - x0;
                    while (l > 0 && g[l - 1]) l--;
                    while (r < g.Length - 1 && g[r + 1]) r++;
                    pieces.Add((a, x0 + l));
                    a = x0 + r + 1;
                }
            }

            if (pieces.Count == 0)
            {
                outLines.Add(ln);
                continue;
            }

            pieces.Add((a, ln.Box[2]));
            var kept = pieces.Where(pq => pq.Item2 - pq.Item1 >= ln.H && InkedBetween(x0, inked, pq.Item1, pq.Item2)).Select(pq => Cut(ln, pq.Item1, pq.Item2)).ToList();
            outLines.AddRange(kept.Count > 0 ? kept : [ln]);
        }

        return outLines;
    }

    /// <summary>
    /// <c>split_aligned(gray, lines)</c>: cut a long line at a blank gap between two columns — at least
    /// <see cref="AlignEdges"/> nearby lines end at the gap's left edge and as many start at its right edge.
    /// </summary>
    public static List<Line> SplitAligned(GrayImage gray, List<Line> lines)
    {
        if (lines.Count < (2 * AlignEdges) + 1) return lines;
        int hImg = gray.Height, w = gray.Width;
        var ink = new LazyInk(gray, PageBg(gray));
        int n = lines.Count;
        var cyB = new float[n];
        for (int i = 0; i < n; i++) cyB[i] = (lines[i].Box[1] + lines[i].Box[3]) / 2f;
        var outLines = new List<Line>();
        for (int k = 0; k < n; k++)
        {
            Line ln = lines[k];
            int x0 = IntMax0(ln.Box[0]), x1 = IntMinN(w, ln.Box[2]);
            float[] c = ln.Centre;
            if (x1 - x0 < GutterMinLine * ln.H || Math.Abs((double)(c[^1] - c[1])) >= 0.5 * ln.H)
            {
                outLines.Add(ln);
                continue;
            }

            double y = MedianY(c);
            int y0 = (int)Math.Max(0, y - (0.35 * ln.H)), y1 = (int)Math.Min(hImg, y + (0.35 * ln.H) + 1);
            bool[] inked = ink.AnyColumns(y0, y1, x0, x1);
            if (Sum(inked) < 2 * ln.H)
            {
                outLines.Add(ln);
                continue;
            }

            bool[] g = BlankRuns(inked, Math.Max(2, (int)(GutterGap * ln.H)));
            float yf = (float)y, winLim = (float)(AlignWin * ln.H);
            var win = new bool[n];
            var near = new bool[n];
            float nearLim = (float)(0.8 * (x1 - x0));
            for (int i = 0; i < n; i++)
            {
                win[i] = MathF.Abs(cyB[i] - yf) < winLim;
            }

            win[k] = false;
            for (int i = 0; i < n; i++) near[i] = win[i] && lines[i].Box[2] - lines[i].Box[0] < nearLim;
            double tol = AlignTol * ln.H;
            float tolf = (float)tol;
            var pieces = new List<(double, double)>();
            double a = ln.Box[0];
            for (int i = 0; i < g.Length;)
            {
                if (!g[i])
                {
                    i++;
                    continue;
                }

                int j = i;
                while (j < g.Length && g[j]) j++;
                int l = x0 + i, r = x0 + j;
                int ends = 0, starts = 0, cross = 0;
                float lf = l, rf = r, lmt = (float)(l - tol), rpt = (float)(r + tol);
                for (int q = 0; q < n; q++)
                {
                    float[] bq = lines[q].Box;
                    if (near[q] && MathF.Abs(bq[2] - lf) < tolf) ends++;
                    if (near[q] && MathF.Abs(bq[0] - rf) < tolf) starts++;
                    if (win[q] && bq[0] < lmt && bq[2] > rpt) cross++;
                }

                if (ends >= AlignEdges && starts >= AlignEdges && cross < Math.Min(ends, starts) && l - a >= GutterMinCol * ln.H
                    && x1 - r >= GutterMinCol * ln.H)
                {
                    pieces.Add((a, l));
                    a = r;
                }

                i = j;
            }

            if (pieces.Count == 0)
            {
                outLines.Add(ln);
                continue;
            }

            pieces.Add((a, ln.Box[2]));
            var kept = pieces.Where(pq => pq.Item2 - pq.Item1 >= ln.H && InkedBetween(x0, inked, pq.Item1, pq.Item2)).Select(pq => Cut(ln, pq.Item1, pq.Item2)).ToList();
            outLines.AddRange(kept.Count > 0 ? kept : [ln]);
        }

        return outLines;
    }

    /// <summary>
    /// <c>split_channels(gray, lines)</c>: on dense pages (at least <see cref="ChanMinLines"/> lines), cut a long line
    /// where a vertical blank channel at least <see cref="ChanGap"/> line heights wide runs through the window
    /// <see cref="ChanWin"/> line heights above and below it, with the line's own ink on both sides.
    /// </summary>
    public static List<Line> SplitChannels(GrayImage gray, List<Line> lines)
    {
        if (lines.Count < Math.Max(4, ChanMinLines)) return lines;
        int hImg = gray.Height, w = gray.Width;
        var ink = new LazyInk(gray, PageBg(gray));
        var outLines = new List<Line>();
        foreach (Line ln in lines)
        {
            int x0 = IntMax0(ln.Box[0]), x1 = IntMinN(w, ln.Box[2]);
            double h = ln.H;
            if (h < 4 || x1 - x0 < 2 * ChanSide * h)
            {
                outLines.Add(ln);
                continue;
            }

            int y0 = (int)MathF.Max(0f, ln.Box[1] - (float)(ChanWin * h));
            float y1f = ln.Box[3] + (float)(ChanWin * h);
            int y1 = (int)(y1f < hImg ? y1f : hImg);
            bool[] anyInk = ink.AnyColumns(y0, y1, x0, x1);
            int oy0 = IntMax0(ln.Box[1]);
            int oy1 = IntMinN(hImg, ln.Box[3]) + 1;
            bool[] own = ink.AnyColumns(oy0, oy1, x0, x1);
            bool[] g = BlankRuns(anyInk, Math.Max(2, (int)(ChanGap * h)));
            var pieces = new List<(double, double)>();
            double a = ln.Box[0];
            for (int i = 0; i < g.Length;)
            {
                if (!g[i])
                {
                    i++;
                    continue;
                }

                int j = i;
                while (j < g.Length && g[j]) j++;
                int l = x0 + i, r = x0 + j;
                if (l - a >= ChanSide * h && x1 - r >= ChanSide * h && Any(own, 0, i) && Any(own, j, own.Length))
                {
                    pieces.Add((a, l));
                    a = r;
                }

                i = j;
            }

            if (pieces.Count == 0)
            {
                outLines.Add(ln);
                continue;
            }

            pieces.Add((a, ln.Box[2]));
            var kept = pieces.Where(pq => pq.Item2 - pq.Item1 >= h && Any(own, Math.Max(0, (int)pq.Item1 - x0), Math.Max(0, (int)pq.Item2 - x0)))
                .Select(pq => Cut(ln, pq.Item1, pq.Item2)).ToList();
            outLines.AddRange(kept.Count > 0 ? kept : [ln]);
        }

        return outLines;
    }
}
