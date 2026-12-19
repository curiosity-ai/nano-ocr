using System.Runtime.Intrinsics;
using NanoOcr.Imaging;

namespace NanoOcr;

/// <summary>
/// Port of <c>rules.py</c>: ruling lines from pixels. A rule is a long thin run of dark pixels: horizontal ones survive a
/// morphological opening with a wide flat kernel, vertical ones with a tall narrow one; opened pixels are grouped into
/// connected pieces, each one rule box (a thick piece gives its two long edges); pieces inside a text segment are
/// dropped.
/// </summary>
public static class Rules
{
    public const double MinHUnits = 3.0;
    public const double MinVUnits = 1.6;
    public const double MinFrac = 0.02;
    public const double ThinUnits = 0.35;
    public const double BandRatio = 4.0;
    public const int MaxSide = 2000;
    public const int MaxRules = 300;

    /// <summary>A page image's working copy and the pieces found on it per (lh, lv), kept while the image lives (Python
    /// caches the last page image; pages read concurrently each keep their own).</summary>
    private sealed class Prepared(double s, int h, int w, GrayImage b)
    {
        public readonly double S = s;
        public readonly int H = h, W = w;
        public readonly GrayImage B = b;
        public readonly Dictionary<(int, int), (List<int[]> H, List<int[]> V)> Pieces = [];
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<GrayImage, Prepared> Cache = [];

    /// <summary><c>_binary(gray)</c>: dark against its 31×31 neighbourhood by 20 levels, or darker than Otsu's threshold (at most 160); 0/1.</summary>
    public static GrayImage Binary(GrayImage g)
    {
        GrayImage bg = Cv.Blur(g, 31, 31);
        double t = Cv.OtsuThreshold(g.Pixels.AsSpan(0, g.Width * g.Height));
        // (sat(g + 20) < bg) | (g < min(t, 160)), fused: g < x for a whole g is g < ceil(x)
        int tc = (int)Math.Clamp(Math.Ceiling(Math.Min(t, 160)), 0, 255);
        var m = new GrayImage(g.Width, g.Height);
        int n = g.Width * g.Height, i = 0;
        ReadOnlySpan<byte> gs = g.Pixels.AsSpan(0, n), bs = bg.Pixels.AsSpan(0, n);
        Span<byte> ms = m.Pixels.AsSpan(0, n);
        var v235 = Vector512.Create((byte)235);
        var v20 = Vector512.Create((byte)20);
        var vt = Vector512.Create((byte)tc);
        var one = Vector512.Create((byte)1);
        for (; i + Vector512<byte>.Count <= n; i += Vector512<byte>.Count)
        {
            Vector512<byte> gv = Vector512.Create(gs.Slice(i, Vector512<byte>.Count));
            Vector512<byte> bv = Vector512.Create(bs.Slice(i, Vector512<byte>.Count));
            Vector512<byte> c = Vector512.LessThan(Vector512.Min(gv, v235) + v20, bv) | Vector512.LessThan(gv, vt);
            (c & one).CopyTo(ms.Slice(i));
        }

        for (; i < n; i++) ms[i] = (byte)(Math.Min(gs[i] + 20, 255) < bs[i] || gs[i] < tc ? 1 : 0);
        return m;
    }

    /// <summary>
    /// <c>_pieces(mask, horizontal, join)</c>: connected pieces of the mask after a slight dilation across the rule
    /// direction, as (x0, y0, x1, y1); only the mask's bounding box (plus the dilation's reach, its origin on an even
    /// pixel) is labelled, which decides OpenCV's piece order.
    /// </summary>
    private static List<int[]> Pieces(GrayImage mask, bool horizontal, int join)
    {
        int h = mask.Height, w = mask.Width;
        int r0 = -1, r1 = -1, c0 = int.MaxValue, c1 = -1;
        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> row = mask.Pixels.AsSpan(y * w, w);
            int first = row.IndexOfAnyExcept((byte)0);
            if (first < 0) continue;
            if (r0 < 0) r0 = y;
            r1 = y;
            c0 = Math.Min(c0, first);
            c1 = Math.Max(c1, row.LastIndexOfAnyExcept((byte)0));
        }

        if (r0 < 0) return [];
        int oy = Math.Max(0, r0 - join) & ~1, ox = Math.Max(0, c0 - join) & ~1;
        int ey = Math.Min(h, r1 + join + 1), ex = Math.Min(w, c1 + join + 1);
        var sub = new GrayImage(ex - ox, ey - oy);
        for (int y = oy; y < ey; y++) mask.Pixels.AsSpan((y * w) + ox, ex - ox).CopyTo(sub.Pixels.AsSpan((y - oy) * sub.Width));
        GrayImage d = horizontal ? Cv.Dilate(sub, 1, join) : Cv.Dilate(sub, join, 1);
        ConnectedComponents.Result cc = Cv.ConnectedComponentsWithStats(d, 8);
        var res = new List<int[]>();
        for (int l = 1; l < cc.Count; l++)
        {
            var st = cc.Stats[l];
            res.Add([st.Left + ox, st.Top + oy, st.Left + ox + st.Width, st.Top + oy + st.Height]);
        }

        return res;
    }

    /// <summary><c>_prep(gray)</c>: (scale, working size, binary), cached for the page image.</summary>
    private static Prepared Prep(GrayImage gray)
    {
        if (Cache.TryGetValue(gray, out Prepared? p)) return p;
        int hh = gray.Height, ww = gray.Width;
        double s = Math.Min(1.0, MaxSide / (double)Math.Max(hh, ww));
        GrayImage g = s < 1 ? Pyramid.Area(gray, Math.Max(1, (int)(ww * s)), Math.Max(1, (int)(hh * s))) : gray;
        GrayImage b = Binary(g);
        return Cache.GetValue(gray, _ => new Prepared(s, g.Height, g.Width, b));
    }

    /// <summary>
    /// <c>cv2.morphologyEx(mask, MORPH_OPEN, ones((1, k)))</c> for a 0/1 mask, by runs: within a run [s, e) of ones the
    /// erosion keeps the x whose window <c>[x − a, x − a + k)</c> (cut to the row) lies in the run, an interval [p, q), and
    /// the dilation (the same window) sets <c>[p + a − k + 1, q + a)</c>; OpenCV's borders never win (a = k / 2).
    /// </summary>
    internal static GrayImage OpenRows(GrayImage mask, int k)
    {
        int w = mask.Width, h = mask.Height, a = k / 2;
        var o = new GrayImage(w, h);
        if (k <= 1)
        {
            mask.Pixels.AsSpan(0, w * h).CopyTo(o.Pixels);
            return o;
        }

        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> row = mask.Pixels.AsSpan(y * w, w);
            Span<byte> dst = o.Pixels.AsSpan(y * w, w);
            int x = 0;
            while (x < w)
            {
                int s0 = row[x..].IndexOfAnyExcept((byte)0);
                if (s0 < 0) break;
                s0 += x;
                int e = row[s0..].IndexOf((byte)0);
                int e0 = e < 0 ? w : s0 + e;
                int p = s0 == 0 ? 0 : s0 + a;              // eroded run [p, q)
                int q = e0 == w ? w : e0 + a - k + 1;
                if (q > p)
                {
                    int lo = Math.Max(0, p + a - k + 1), hi = Math.Min(w, q + a);
                    dst[lo..hi].Fill(1);
                }

                x = e0;
            }
        }

        return o;
    }

    /// <summary>
    /// <c>find_rules(gray, unit, seg_boxes)</c> → (horizontal rules <c>[M, 4]</c>, vertical rules <c>[M, 4]</c>), float32
    /// page pixels. <paramref name="unit"/> is the median text-line height (sets the minimum rule length).
    /// </summary>
    public static (List<float[]> Hr, List<float[]> Vr) FindRules(GrayImage gray, double unit, IReadOnlyList<float[]>? segBoxes = null)
    {
        Prepared prep = Prep(gray);
        var (s, h, w, b) = (prep.S, prep.H, prep.W, prep.B);
        double u = Math.Max(unit * s, 4.0);
        int lh = (int)Math.Max(MinHUnits * u, MinFrac * w);
        int lv = (int)Math.Max(MinVUnits * u, MinFrac * h);
        (List<int[]> H, List<int[]> V) pk;
        bool hit;
        lock (prep.Pieces)
        {
            hit = prep.Pieces.TryGetValue((lh, lv), out pk);
        }

        if (!hit)
        {
            List<int[]>? ph = null, pv = null;   // horizontal and vertical are independent: at once
            Core.Parallelism.Jobs([1.0, 1.0], j =>
            {
                if (j == 0) ph = Pieces(OpenRows(b, lh), true, 3);   // OpenRows = Cv.MorphologyEx(b, MorphOp.Open, lh, 1) on a 0/1 mask
                else pv = Pieces(Cv.MorphologyEx(b, MorphOp.Open, 1, lv), false, 3);
            });
            pk = (ph!, pv!);
            lock (prep.Pieces)
            {
                prep.Pieces[(lh, lv)] = pk;
            }
        }

        double thin = ThinUnits * u;
        var hr = new List<int[]>();
        var vr = new List<int[]>();
        foreach (int[] p in pk.H)
        {
            int x0 = p[0], y0 = p[1], x1 = p[2], y1 = p[3];
            if (x1 - x0 < lh) continue;
            if (y1 - y0 > thin)
            {
                if (x1 - x0 < Math.Max(BandRatio * (y1 - y0), 2 * lh)) continue;
                hr.Add([x0, y0, x1, y0 + 1]);
                hr.Add([x0, y1 - 1, x1, y1]);
            }
            else
            {
                hr.Add([x0, y0, x1, y1]);
            }
        }

        foreach (int[] p in pk.V)
        {
            int x0 = p[0], y0 = p[1], x1 = p[2], y1 = p[3];
            if (y1 - y0 < lv) continue;
            if (x1 - x0 > thin)
            {
                if (y1 - y0 < Math.Max(BandRatio * (x1 - x0), 2 * lv)) continue;
                vr.Add([x0, y0, x0 + 1, y1]);
                vr.Add([x1 - 1, y0, x1, y1]);
            }
            else
            {
                vr.Add([x0, y0, x1, y1]);
            }
        }

        float sf = (float)s;
        List<float[]> hrf = Longest([.. hr.Select(r => r.Select(v => v / sf).ToArray())], 0);
        List<float[]> vrf = Longest([.. vr.Select(r => r.Select(v => v / sf).ToArray())], 1);
        if (segBoxes is { Count: > 0 })
        {
            hrf = [.. hrf.Where((r, i) => !Inside(r, segBoxes, 0))];
            vrf = [.. vrf.Where((r, i) => !Inside(r, segBoxes, 1))];
        }

        return (hrf, vrf);
    }

    /// <summary><c>_longest(r, axis)</c>: the <see cref="MaxRules"/> longest (stable order by decreasing length).</summary>
    private static List<float[]> Longest(List<float[]> r, int axis)
    {
        if (r.Count <= MaxRules) return r;
        return [.. r.Select((v, i) => (v, i)).OrderBy(t => -(t.v[2 + axis] - t.v[axis])).ThenBy(t => t.i).Take(MaxRules).Select(t => t.v)];
    }

    /// <summary>
    /// <c>_inside(r, sb, along)</c> for one rule: a stroke of a segment's letters, not a rule — horizontal: within the
    /// box's middle 80% vertically and mostly within it horizontally; vertical: no longer than the box is tall (80%
    /// overlap) and inside it horizontally.
    /// </summary>
    private static bool Inside(float[] q, IReadOnlyList<float[]> sb, int along)
    {
        foreach (float[] s in sb)
        {
            bool iny, inx;
            if (along == 0)
            {
                float yc = (q[1] + q[3]) / 2f;
                float hgt = s[3] - s[1];
                iny = yc > s[1] + (0.1f * hgt) && yc < s[3] - (0.1f * hgt);
                float ov = MathF.Min(q[2], s[2]) - MathF.Max(q[0], s[0]);
                inx = ov > 0.8f * (q[2] - q[0]);
            }
            else
            {
                float ov = MathF.Min(q[3], s[3]) - MathF.Max(q[1], s[1]);
                iny = ov > 0.8f * (q[3] - q[1]);
                float xc = (q[0] + q[2]) / 2f;
                inx = xc > s[0] + 1f && xc < s[2] - 1f;
            }

            if (iny && inx) return true;
        }

        return false;
    }
}
