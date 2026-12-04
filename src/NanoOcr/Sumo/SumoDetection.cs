using System.Buffers;
using NanoOcr.Imaging;
using NanoOcr.Pipeline;

namespace NanoOcr.Sumo;

/// <summary>
/// <c>sumoocr/det.py</c>: the detector's input size, the DB post-processing, the reading order and
/// the box levelling. Quads are four float32 points, top-left, top-right, bottom-right, bottom-left.
/// </summary>
internal static class SumoDetection
{
    /// <summary><c>det_input_size(h, w, scale, max_pixels)</c>: multiples of 32 near the scaled size.</summary>
    public static (int Height, int Width) InputSize(int h, int w, double scale, double maxPixels)
    {
        if (maxPixels > 0 && (double)h * w * scale * scale > maxPixels)
        {
            scale = Math.Sqrt(maxPixels / ((double)h * w));
        }

        return (Math.Max(32, (int)Py.Round(h * scale / 32.0) * 32), Math.Max(32, (int)Py.Round(w * scale / 32.0) * 32));
    }

    /// <summary><c>_order_quad(pts)</c>: stable sort by x; each pair ordered by y.</summary>
    public static PointF[] OrderQuad(ReadOnlySpan<PointF> pts)
    {
        Span<int> o = [0, 1, 2, 3];
        // A stable insertion sort by x (numpy's argsort(kind="stable")).
        for (int i = 1; i < 4; i++)
        {
            int k = o[i];
            int j = i - 1;
            while (j >= 0 && pts[o[j]].X > pts[k].X)
            {
                o[j + 1] = o[j];
                j--;
            }

            o[j + 1] = k;
        }

        PointF l0 = pts[o[0]], l1 = pts[o[1]], r0 = pts[o[2]], r1 = pts[o[3]];
        (PointF tl, PointF bl) = l0.Y <= l1.Y ? (l0, l1) : (l1, l0);
        (PointF tr, PointF br) = r0.Y <= r1.Y ? (r0, r1) : (r1, r0);
        return [tl, tr, br, bl];
    }

    /// <summary>
    /// The box score of <c>db_postprocess</c>: the box's points less the clipped bounding box's
    /// corner, truncated to int, filled (<c>cv2.fillPoly</c>), and the masked mean of the map
    /// (<c>cv2.mean</c>).
    /// </summary>
    public static double BoxScore(ReadOnlySpan<float> prob, int w, int h, ReadOnlySpan<PointF> pts, out int area)
    {
        float minX = pts[0].X, maxX = pts[0].X, minY = pts[0].Y, maxY = pts[0].Y;
        for (int j = 1; j < pts.Length; j++)
        {
            minX = Math.Min(minX, pts[j].X);
            maxX = Math.Max(maxX, pts[j].X);
            minY = Math.Min(minY, pts[j].Y);
            maxY = Math.Max(maxY, pts[j].Y);
        }

        int xmin = Math.Clamp((int)MathF.Floor(minX), 0, w - 1), xmax = Math.Clamp((int)MathF.Ceiling(maxX), 0, w - 1);
        int ymin = Math.Clamp((int)MathF.Floor(minY), 0, h - 1), ymax = Math.Clamp((int)MathF.Ceiling(maxY), 0, h - 1);
        int mw = xmax - xmin + 1, mh = ymax - ymin + 1;
        byte[] mask = ArrayPool<byte>.Shared.Rent(mw * mh);
        Span<byte> m = mask.AsSpan(0, mw * mh);
        m.Clear();
        Span<PointI> q = stackalloc PointI[4];
        for (int j = 0; j < 4; j++)
        {
            // float32 minus a Python int stays float32; astype(int32) truncates.
            q[j] = new PointI((int)(pts[j].X - xmin), (int)(pts[j].Y - ymin));
        }

        CvDraw.FillPoly(m, mw, mh, q, 1);
        area = m.Count((byte)1);
        double score = CvDraw.MeanMasked(prob, w, xmin, ymin, mw, mh, m);
        ArrayPool<byte>.Shared.Return(mask);
        return score;
    }

    /// <summary>
    /// <c>db_postprocess(prob, thresh, box_thresh, unclip_ratio)</c>: binarize, 2 × 2 dilation,
    /// <c>findContours(RETR_LIST, CHAIN_APPROX_SIMPLE)</c>, <c>minAreaRect</c>, the masked mean inside
    /// the box, and the analytic unclip (the rectangle grown by <c>d = area·ratio / perimeter</c>).
    /// </summary>
    public static List<PointF[]> Postprocess(ReadOnlySpan<float> prob, int w, int h, float thresh, double boxThresh, double unclipRatio,
        int maxCandidates = 5000, double minSize = 3.0)
    {
        int n = w * h;
        byte[] bits = ArrayPool<byte>.Shared.Rent(n);
        byte[] dil = ArrayPool<byte>.Shared.Rent(n);
        for (int i = 0; i < n; i++)
        {
            bits[i] = prob[i] > thresh ? (byte)1 : (byte)0;
        }

        CvContours.Dilate2x2(bits.AsSpan(0, n), dil.AsSpan(0, n), w, h);
        List<PointI[]> contours = CvContours.FindList(dil.AsSpan(0, n), w, h);
        ArrayPool<byte>.Shared.Return(bits);
        ArrayPool<byte>.Shared.Return(dil);

        var quads = new List<PointF[]>();
        int count = Math.Min(contours.Count, maxCandidates);
        for (int c = 0; c < count; c++)
        {
            RotatedRect r = CvGeometry.MinAreaRect(contours[c]);
            double rw = r.Width, rh = r.Height;
            if (Math.Min(rw, rh) < minSize)
            {
                continue;
            }

            PointF[] pts = CvGeometry.BoxPoints(r);
            if (BoxScore(prob, w, h, pts, out _) < boxThresh)
            {
                continue;
            }

            double d = rw * rh * unclipRatio / (2.0 * (rw + rh));
            double nw = rw + (2 * d), nh = rh + (2 * d);
            if (Math.Min(nw, nh) < minSize + 2)
            {
                continue;
            }

            quads.Add(OrderQuad(CvGeometry.BoxPoints(r with { Width = (float)nw, Height = (float)nh })));
        }

        return quads;
    }

    /// <summary><c>np.linalg.norm(a - b)</c> of two float32 points (the dot product rounded to float32, then its root).</summary>
    public static float Norm(PointF a, PointF b)
    {
        float dx = a.X - b.X, dy = a.Y - b.Y;
        return MathF.Sqrt((float)(((double)dx * dx) + ((double)dy * dy)));
    }

    /// <summary>
    /// <c>sort_reading_order(quads, y_tol)</c>: by centre y then left x; a box joins the current line
    /// when its centre is within <paramref name="yTol"/> × the line's first box's height of it.
    /// </summary>
    public static int[] SortReadingOrder(IReadOnlyList<PointF[]> quads, double yTol = 0.5)
    {
        int n = quads.Count;
        if (n == 0)
        {
            return [];
        }

        var cy = new double[n];
        var hh = new double[n];
        var cx = new double[n];
        Span<float> ys = stackalloc float[4];
        for (int i = 0; i < n; i++)
        {
            PointF[] q = quads[i];
            for (int j = 0; j < 4; j++)
            {
                ys[j] = q[j].Y;
            }

            cy[i] = Py.Mean(ys);
            float ymax = Math.Max(Math.Max(ys[0], ys[1]), Math.Max(ys[2], ys[3]));
            float ymin = Math.Min(Math.Min(ys[0], ys[1]), Math.Min(ys[2], ys[3]));
            hh[i] = Math.Max(1.0, ymax - ymin);
            cx[i] = Math.Min(Math.Min(q[0].X, q[1].X), Math.Min(q[2].X, q[3].X));
        }

        int[] order = Enumerable.Range(0, n).OrderBy(i => cy[i]).ThenBy(i => cx[i]).ToArray();
        var lines = new List<List<int>>();
        double refY = 0, refH = 0;
        foreach (int i in order)
        {
            if (lines.Count > 0 && Math.Abs(cy[i] - refY) <= yTol * refH)
            {
                lines[^1].Add(i);
            }
            else
            {
                lines.Add([i]);
                (refY, refH) = (cy[i], hh[i]);
            }
        }

        return lines.SelectMany(l => l.OrderBy(j => cx[j])).ToArray();
    }

    /// <summary>Python's <c>(a + 45.0) % 90.0 - 45.0</c> (<c>_mod90</c>; the remainder takes the divisor's sign).</summary>
    private static double Mod90(double a)
    {
        double x = a + 45.0;
        double m = x % 90.0; // C's fmod; Python then moves it to the divisor's sign
        if (m < 0)
        {
            m += 90.0;
        }

        return m - 45.0;
    }

    /// <summary>
    /// <c>level_quads(quads, max_growth, min_deg, ref_lines, neighbours, square)</c>: a box more than
    /// <paramref name="minDeg"/> off both the page angle and the length-weighted median angle of its
    /// nearest line-like neighbours becomes its bounding rectangle along that angle, when that grows
    /// it by at most <paramref name="maxGrowth"/> (one glyph is levelled in place). In float64, as numpy.
    /// </summary>
    public static List<PointF[]> LevelQuads(IReadOnlyList<PointF[]> quads, double maxGrowth, double minDeg = 1.0, int refLines = 3,
        int neighbours = 10, double square = 1.5)
    {
        var output = new List<PointF[]>(quads);
        int n = quads.Count;
        if (maxGrowth <= 0 || n < refLines)
        {
            return output;
        }

        var q = new (double X, double Y)[n, 4];
        var l1 = new double[n];
        var l2 = new double[n];
        var ang = new double[n];
        var cen = new (double X, double Y)[n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                q[i, j] = (quads[i][j].X, quads[i][j].Y);
            }

            double e1x = q[i, 1].X - q[i, 0].X, e1y = q[i, 1].Y - q[i, 0].Y;
            double e2x = q[i, 3].X - q[i, 0].X, e2y = q[i, 3].Y - q[i, 0].Y;
            l1[i] = Hypot(e1x, e1y);
            l2[i] = Hypot(e2x, e2y);
            ang[i] = Mod90(Math.Atan2(e1y, e1x) * (180.0 / Math.PI));
            cen[i] = ((((q[i, 0].X + q[i, 1].X) + q[i, 2].X) + q[i, 3].X) / 4, (((q[i, 0].Y + q[i, 1].Y) + q[i, 2].Y) + q[i, 3].Y) / 4);
        }

        int[] lines = Enumerable.Range(0, n).Where(i => Math.Max(l1[i], l2[i]) >= 3.0 * Math.Min(l1[i], l2[i])).ToArray();
        if (lines.Length < refLines)
        {
            return output;
        }

        double page = Py.Median(lines.Select(i => ang[i]).ToArray());
        for (int i = 0; i < n; i++)
        {
            if (!(Math.Abs(Mod90(ang[i] - page)) > minDeg))
            {
                continue;
            }

            int[] near = lines
                .OrderBy(j => Sq(cen[j].X - cen[i].X) + Sq(cen[j].Y - cen[i].Y))
                .Where(j => j != i)
                .Take(neighbours)
                .ToArray();
            double[] off = near.Select(j => Mod90(ang[j] - page)).ToArray();
            int[] o = Enumerable.Range(0, off.Length).OrderBy(k => off[k]).ToArray();
            var cum = new double[o.Length];
            double acc = 0;
            for (int k = 0; k < o.Length; k++)
            {
                acc += Math.Max(l1[near[o[k]]], l2[near[o[k]]]);
                cum[k] = acc;
            }

            // np.searchsorted(cum, cum[-1] / 2): the first index whose sum reaches half.
            double half = cum[^1] / 2.0;
            int at = 0;
            while (at < cum.Length && cum[at] < half)
            {
                at++;
            }

            double refAngle = page + off[o[at]];
            if (Math.Abs(Mod90(ang[i] - refAngle)) <= minDeg)
            {
                continue;
            }

            double t = refAngle * (Math.PI / 180.0);
            double ux = Math.Cos(t), uy = Math.Sin(t), vx = -Math.Sin(t), vy = Math.Cos(t);
            double sMin, sMax, rMin, rMax;
            if (Math.Max(l1[i], l2[i]) < square * Math.Min(l1[i], l2[i]))
            {
                double cs = (cen[i].X * ux) + (cen[i].Y * uy), cr = (cen[i].X * vx) + (cen[i].Y * vy);
                (sMin, sMax, rMin, rMax) = (cs - (l1[i] / 2), cs + (l1[i] / 2), cr - (l2[i] / 2), cr + (l2[i] / 2));
            }
            else
            {
                (sMin, sMax, rMin, rMax) = (double.MaxValue, double.MinValue, double.MaxValue, double.MinValue);
                for (int j = 0; j < 4; j++)
                {
                    double s = (q[i, j].X * ux) + (q[i, j].Y * uy), r = (q[i, j].X * vx) + (q[i, j].Y * vy);
                    (sMin, sMax, rMin, rMax) = (Math.Min(sMin, s), Math.Max(sMax, s), Math.Min(rMin, r), Math.Max(rMax, r));
                }

                if ((sMax - sMin) * (rMax - rMin) > maxGrowth * l1[i] * l2[i])
                {
                    continue;
                }
            }

            PointF P(double s0, double r0) => new((float)((s0 * ux) + (r0 * vx)), (float)((s0 * uy) + (r0 * vy)));
            output[i] = OrderQuad([P(sMin, rMin), P(sMax, rMin), P(sMax, rMax), P(sMin, rMax)]);
        }

        return output;
    }

    private static double Sq(double v) => v * v;

    /// <summary><c>np.hypot</c> (C's <c>hypot</c>).</summary>
    private static double Hypot(double x, double y) => double.Hypot(x, y);
}
