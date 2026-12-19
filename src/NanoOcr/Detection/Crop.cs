using NanoOcr.Imaging;

namespace NanoOcr;

/// <summary>
/// <c>crop.py</c>'s module state: <c>FORCE_FLIP</c> (strips cut while set are read as light type — the dual-polarity
/// re-read) and <c>CAND_LOG</c> (per <see cref="Crop.StripInk(GrayImage, ReadOnlySpan{float}, double)"/> call, the
/// dual-polarity candidate flag, which the pipeline clears before and reads after its line pass).
/// </summary>
public sealed class CropState
{
    /// <summary><c>FORCE_FLIP[0]</c>.</summary>
    public bool ForceFlip { get; set; }

    /// <summary><c>CAND_LOG</c>.</summary>
    public List<bool> CandLog { get; } = [];
}

/// <summary>
/// Port of <c>crop.py</c>: line crops for the recognizer — the line resampled along its centre line, as an ink map.
/// The native <c>straighten.c</c> / <c>inkmap.c</c> fast paths are not ported; this is the Python / OpenCV path, which
/// they reproduce byte for byte.
/// </summary>
/// <remarks>
/// Centre lines are <c>float[]</c> of x, y pairs (numpy's <c>[n, 2]</c> float32). The module state lives in a
/// <see cref="CropState"/>: every function takes one, and the overloads without it use <see cref="Default"/> (one per
/// thread, as the Python module's is one per process).
/// </remarks>
public static class Crop
{
    /// <summary><c>HEIGHT</c>: rows of a crop.</summary>
    public const int Height = 32;
    public const double PadY = 0.25;
    public const double PadX = 0.25;
    public const double PaperPct = 90;
    public const double InkPct = 3;
    public const double MinContrast = 40.0;
    public const int DarkMedian = 100;
    public const int MaxWidth = 4096;

    /// <summary><c>LIGHT_TYPE</c>: light type on a mid-grey ground is flipped first.</summary>
    public const bool LightType = true;

    /// <summary><c>DP_LIGHT</c> (= pipeline.DUALPOL_LIGHT).</summary>
    public const double DpLight = 0.03;

    [ThreadStatic]
    private static CropState? _default;

    /// <summary>
    /// <c>[f(i) for i in range(n)]</c> where each call may log to <paramref name="state"/>: run on the kernels' threads, each
    /// chunk with a state of its own (the same <see cref="CropState.ForceFlip"/>), the log entries appended in item order —
    /// what running them one after another does.
    /// </summary>
    public static T[] Map<T>(int n, CropState state, Func<int, CropState, T> f)
    {
        var res = new T[n];
        if (Core.Parallelism.Workers <= 1 || n < 2)
        {
            for (int i = 0; i < n; i++) res[i] = f(i, state);
            return res;
        }

        var logs = new List<bool>[n];
        bool flip = state.ForceFlip;
        Core.Parallelism.For(n, (long)n << 20, (a, b) =>
        {
            var st = new CropState { ForceFlip = flip };
            for (int i = a; i < b; i++)
            {
                res[i] = f(i, st);
                logs[i] = [.. st.CandLog];
                st.CandLog.Clear();
            }
        });
        foreach (List<bool> l in logs) state.CandLog.AddRange(l);
        return res;
    }

    /// <summary>This thread's module state (Python's module globals).</summary>
    public static CropState Default => _default ??= new CropState();

    /// <summary>
    /// <c>straighten(gray, centre, H)</c>: uint8 strip <c>[2·half + 1, cols]</c> sampled along the centre line —
    /// <c>cv2.remap</c> (bilinear, constant 255) at <c>y = interp(x) + row</c>, x the integer columns
    /// <c>floor(x0 − ext) .. ceil(x1 + ext)</c>.
    /// </summary>
    public static GrayImage Straighten(GrayImage gray, ReadOnlySpan<float> centre, double h)
    {
        var (xs, yc, half) = StripGrid(centre, h);
        return Cv.RemapWholeColumns(gray, xs, yc, half, 255);   // cv2.remap over the strip's grid (xs are whole)
    }

    /// <summary>The strip's columns (float32), the centre's y at each (float32) and <c>half</c>.</summary>
    private static (float[] Xs, float[] Yc, int Half) StripGrid(ReadOnlySpan<float> centre, double h)
    {
        h = Math.Max(h, 2.0);
        int half = (int)NpDet.Round(h * (0.5 + PadY));
        double ext = h * PadX;
        double[] cx, cy;
        if (centre.Length == 2)
        {
            // c + [[1.0, 0.0]] is float64: the duplicated point is exact either way.
            cx = [centre[0], (double)centre[0] + 1.0];
            cy = [centre[1], centre[1]];
        }
        else
        {
            int m = centre.Length / 2;
            cx = new double[m];
            cy = new double[m];
            for (int i = 0; i < m; i++)
            {
                cx[i] = centre[2 * i];
                cy[i] = centre[(2 * i) + 1];
            }
        }

        double x0 = cx[0] - ext, x1 = cx[^1] + ext;
        double start = Math.Floor(x0), stop = Math.Ceiling(x1) + 1;
        int n = Math.Max(0, (int)Math.Ceiling(stop - start));
        var xs = new float[n];
        var xd = new double[n];
        for (int i = 0; i < n; i++)
        {
            xs[i] = (float)(start + i);
            xd[i] = xs[i];
        }

        double[] y = NpDet.Interp(xd, cx, cy);
        var yc = new float[n];
        for (int i = 0; i < n; i++) yc[i] = (float)y[i];
        return (xs, yc, half);
    }

    /// <summary><c>strip_ink(gray, centre, H)</c>: (<c>ink_map(straighten(...))</c>, the strip's shape (rows, cols)); logs the candidate flag.</summary>
    public static (FloatImage Ink, int Rows, int Cols) StripInk(GrayImage gray, ReadOnlySpan<float> centre, double h, CropState state)
    {
        GrayImage strip = Straighten(gray, centre, h);
        state.CandLog.Add(DpCand(strip));
        return (InkMap(strip, state), strip.Height, strip.Width);
    }

    /// <inheritdoc cref="StripInk(GrayImage, ReadOnlySpan{float}, double, CropState)"/>
    public static (FloatImage Ink, int Rows, int Cols) StripInk(GrayImage gray, ReadOnlySpan<float> centre, double h) => StripInk(gray, centre, h, Default);

    /// <summary><c>_dp_cand(st)</c>: pipeline._dual_polarity's candidate test.</summary>
    public static bool DpCand(GrayImage st)
    {
        int n = st.Width * st.Height;
        if (n < 64) return false;
        var (dark, light, med) = Tails(st);
        if (med < DarkMedian) return false;
        return light >= DpLight && dark >= 0.005;
    }

    /// <summary>(share of pixels below median − 40, share above median + 40, median) from the 256-bin histogram.</summary>
    private static (double Dark, double Light, int Med) Tails(GrayImage st)
    {
        int n = st.Width * st.Height;
        Span<long> h = stackalloc long[256];
        Histogram(st.Pixels.AsSpan(0, n), h);
        long cum = 0;
        int med = 0;
        for (; med < 256; med++)
        {
            cum += h[med];
            if (cum >= n / 2) break;
        }

        long dark = 0, light = 0;
        for (int i = 0; i < Math.Max(0, med - 40); i++) dark += h[i];
        for (int i = Math.Min(256, med + 41); i < 256; i++) light += h[i];
        return ((double)dark / n, (double)light / n, med);
    }

    internal static void Histogram(ReadOnlySpan<byte> px, Span<long> h)
    {
        // four interleaved tables: neighbouring equal pixels do not wait on one counter
        Span<int> t = stackalloc int[1024];
        t.Clear();
        int i = 0;
        for (; i + 4 <= px.Length; i += 4)
        {
            t[px[i]]++;
            t[256 + px[i + 1]]++;
            t[512 + px[i + 2]]++;
            t[768 + px[i + 3]]++;
        }

        for (; i < px.Length; i++) t[px[i]]++;
        for (int k = 0; k < 256; k++) h[k] = (long)t[k] + t[256 + k] + t[512 + k] + t[768 + k];
    }

    /// <summary><c>_light_on_mid(strip)</c>: light type on a ground too light for the DARK_MEDIAN rule.</summary>
    public static bool LightOnMid(GrayImage strip)
    {
        if (strip.Width * strip.Height < 64) return false;
        var (dark, light, med) = Tails(strip);
        if (med < DarkMedian) return false;
        return dark < 0.005 && light >= 0.03;
    }

    /// <summary>
    /// <c>ink_map(strip)</c>: uint8 strip → float32 ink 0..1, polarity and contrast normalised (<c>_ink_map_np</c>:
    /// percentiles from the 256-bin histogram, a 256-entry float32 table).
    /// </summary>
    public static FloatImage InkMap(GrayImage strip, CropState state)
    {
        bool flipped = state.ForceFlip || (LightType && LightOnMid(strip));
        if (flipped)
        {
            var inv = new GrayImage(strip.Width, strip.Height);
            for (int i = 0; i < strip.Width * strip.Height; i++) inv.Pixels[i] = (byte)(255 - strip.Pixels[i]);
            strip = inv;
        }

        return InkMapNp(strip, flipped ? 0.0 : DarkMedian);
    }

    /// <inheritdoc cref="InkMap(GrayImage, CropState)"/>
    public static FloatImage InkMap(GrayImage strip) => InkMap(strip, Default);

    /// <summary><c>_ink_map_np(strip, dark_median)</c>.</summary>
    public static FloatImage InkMapNp(GrayImage strip, double darkMedian)
    {
        int n = strip.Width * strip.Height;
        var outImg = new FloatImage(strip.Width, strip.Height);
        if (n == 0) return outImg;
        Span<long> h = stackalloc long[256];
        Histogram(strip.Pixels.AsSpan(0, n), h);
        Span<long> cum = stackalloc long[256];
        Cum(h, cum);
        bool inv = Pct(cum, n, 50.0) < darkMedian;
        if (inv)
        {
            h.Reverse();
            Cum(h, cum);
        }

        double paper = Pct(cum, n, PaperPct);
        double ink = Pct(cum, n, InkPct);
        ink = Math.Min(ink, paper - MinContrast);
        float fp = (float)paper, den = (float)(paper - ink);
        Span<float> table = stackalloc float[256];
        for (int i = 0; i < 256; i++)
        {
            float s = i;
            if (inv) s = 255.0f - s;
            float v = (fp - s) / den;
            table[i] = v < 0f ? 0f : v > 1f ? 1f : v;   // np.clip (NaN stays NaN: comparisons are false)
        }

        for (int i = 0; i < n; i++) outImg.Data[i] = table[strip.Pixels[i]];
        return outImg;
    }

    private static void Cum(ReadOnlySpan<long> h, Span<long> cum)
    {
        long c = 0;
        for (int i = 0; i < 256; i++) cum[i] = c += h[i];
    }

    /// <summary><c>_pct(cum, n, q)</c>: <c>np.percentile(values, q)</c> (linear) of n uint8 values from their cumulative counts.</summary>
    private static double Pct(ReadOnlySpan<long> cum, long n, double q)
    {
        double pos = (n - 1) * q / 100.0;
        long lo = (long)Math.Floor(pos);
        long hi = Math.Min(lo + 1, n - 1);
        int vlo = SearchRight(cum, lo), vhi = SearchRight(cum, hi);
        return vlo + ((vhi - vlo) * (pos - lo));
    }

    /// <summary><c>np.searchsorted(cum, v, side="right")</c>.</summary>
    private static int SearchRight(ReadOnlySpan<long> cum, long v)
    {
        int i = 0;
        while (i < cum.Length && cum[i] <= v) i++;
        return i;
    }

    /// <summary><c>resize(ink, height)</c>: to <paramref name="height"/> rows (area filter when shrinking, linear when growing), the width in proportion.</summary>
    public static FloatImage Resize(FloatImage ink, int height = 0)
    {
        height = height == 0 ? Height : height;
        int h = ink.Height, w = ink.Width;
        int outW = (int)Math.Min(MaxWidth * height / Height, Math.Max(8, NpDet.Round(w * height / (double)Math.Max(h, 1))));
        return Cv.Resize(ink, outW, height, h > height ? Interpolation.Area : Interpolation.Linear);
    }

    /// <summary><c>crop_line(gray, centre, H)</c>.</summary>
    public static FloatImage CropLine(GrayImage gray, ReadOnlySpan<float> centre, double h, CropState state) => Resize(StripInk(gray, centre, h, state).Ink);

    /// <summary>A crop and its geometry: column u lies at page x = <c>X0 + u·Sx</c>.</summary>
    public readonly record struct Geo(FloatImage Crop, double X0, double Sx);

    /// <summary><c>_geo(gray, centre, H)</c>: ((crop, x0, sx), the strip's ink map).</summary>
    private static (Geo Geo, FloatImage Ink) GeoOf(GrayImage gray, ReadOnlySpan<float> centre, double h, CropState state)
    {
        var (ink, _, cols) = StripInk(gray, centre, h, state);
        FloatImage o = Resize(ink);
        double x0 = Math.Floor((double)centre[0] - (Math.Max(h, 2.0) * PadX));
        return (new Geo(o, x0, cols / (double)Math.Max(o.Width, 1)), ink);
    }

    /// <summary><c>crop_line_geo(gray, centre, H)</c>: (crop, x0, sx).</summary>
    public static Geo CropLineGeo(GrayImage gray, ReadOnlySpan<float> centre, double h, CropState state) => GeoOf(gray, centre, h, state).Geo;

    /// <inheritdoc cref="CropLineGeo(GrayImage, ReadOnlySpan{float}, double, CropState)"/>
    public static Geo CropLineGeo(GrayImage gray, ReadOnlySpan<float> centre, double h) => CropLineGeo(gray, centre, h, Default);

    /// <summary><c>crop_line_geo_hi(gray, centre, H, hi)</c>: (crop_line_geo, the same strip at <paramref name="hi"/> rows on demand).</summary>
    public static (Geo Geo, LazyHi Hi) CropLineGeoHi(GrayImage gray, ReadOnlySpan<float> centre, double h, int hi, CropState state)
    {
        var (geo, ink) = GeoOf(gray, centre, h, state);
        return (geo, new LazyHi(ink, hi));
    }

    /// <inheritdoc cref="CropLineGeoHi(GrayImage, ReadOnlySpan{float}, double, int, CropState)"/>
    public static (Geo Geo, LazyHi Hi) CropLineGeoHi(GrayImage gray, ReadOnlySpan<float> centre, double h, int hi) => CropLineGeoHi(gray, centre, h, hi, Default);

    /// <summary><c>crop_box(gray, box)</c>: a line given as a box — a level centre line through its middle, H its height.</summary>
    public static FloatImage CropBox(GrayImage gray, ReadOnlySpan<float> box, CropState state)
    {
        double x0 = box[0], y0 = box[1], x1 = box[2], y1 = box[3];
        double cy = (y0 + y1) / 2;
        double h = Math.Max(y1 - y0, 2.0);
        return CropLine(gray, [(float)x0, (float)cy, (float)x1, (float)cy], h, state);
    }

    /// <summary><c>TallHi(gray, centre, H, h)</c>: a taller strip of the same line at <c>h</c> rows, cut on first use.</summary>
    public static LazyCrop TallHi(GrayImage gray, float[] centre, double h, int rows, CropState state) =>
        new(() => Resize(GeoOf(gray, centre, h, state).Ink, rows));
}

/// <summary><c>crop.LazyHi</c>: the <c>h</c>-row crop of a strip, resized only when asked for.</summary>
public sealed class LazyHi(FloatImage ink, int h)
{
    private FloatImage? _ink = ink;
    private FloatImage? _v;

    /// <summary>The rows of the crop.</summary>
    public int H { get; } = h;

    /// <summary><c>.get()</c>.</summary>
    public FloatImage Get()
    {
        if (_v is null)
        {
            _v = Crop.Resize(_ink!, H);
            _ink = null;
        }

        return _v;
    }
}

/// <summary><c>crop.TallHi</c>: a crop made on first use.</summary>
public sealed class LazyCrop(Func<FloatImage> make)
{
    private Func<FloatImage>? _make = make;
    private FloatImage? _v;

    /// <summary><c>.get()</c>.</summary>
    public FloatImage Get()
    {
        if (_v is null)
        {
            _v = _make!();
            _make = null;
        }

        return _v;
    }
}
