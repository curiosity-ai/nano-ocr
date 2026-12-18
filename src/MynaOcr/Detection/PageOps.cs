using MynaOcr.Imaging;

namespace MynaOcr;

/// <summary>
/// The pure image operations of <c>pipeline.py</c>: <c>_deskew</c>, <c>_skew_score</c>, <c>_longest_run</c>,
/// <c>_math_pieces</c> (the pipeline calls them from here).
/// </summary>
public static class PageOps
{
    /// <summary><c>DESKEW_MIN</c>: degrees; smaller tilts are left alone.</summary>
    public const double DeskewMin = 0.8;

    /// <summary><c>DESKEW_GAIN</c>: profile sharpness gain over 0° required.</summary>
    public const double DeskewGain = 1.15;

    /// <summary><c>DESKEW_FAST</c>: the score uses at most 100 000 ink points.</summary>
    public const int DeskewCap = 100_000;

    /// <summary>
    /// <c>_skew_score(ys, xs, a, h)</c>: the sharpness of the ink's row profile when the page is turned by
    /// <paramref name="a"/> degrees — the sum of squared counts of <c>int(y·cos t − x·sin t)</c>.
    /// </summary>
    public static double SkewScore(ReadOnlySpan<double> ys, ReadOnlySpan<double> xs, double a, int h)
    {
        double t = a * (Math.PI / 180.0);
        double cos = Math.Cos(t), sin = Math.Sin(t);
        var yr = new long[ys.Length];
        long min = long.MaxValue, max = long.MinValue;
        for (int i = 0; i < ys.Length; i++)
        {
            double p = ys[i] * cos, q = xs[i] * sin;
            long v = (long)(p - q);
            yr[i] = v;
            min = Math.Min(min, v);
            max = Math.Max(max, v);
        }

        var hist = new long[Math.Max(h, (int)(max - min) + 1)];
        foreach (long v in yr) hist[v - min]++;
        double sum = 0;
        foreach (long c in hist) sum += (double)c * c;   // integers below 2^53: any order is exact
        return sum;
    }

    /// <summary>
    /// <c>_deskew(gray)</c>: a scanned page turned a few degrees → (upright image, angle) by the row-profile method (the
    /// angle in −5..5° whose ink rows are sharpest, refined to 0.05°); (gray, 0) when the page is straight or the
    /// estimate is not clearly better than 0°.
    /// </summary>
    public static (GrayImage Gray, double Angle) Deskew(GrayImage gray)
    {
        int h = gray.Height, w = gray.Width;
        double f = Math.Min(1.0, 1200.0 / Math.Max(h, w));
        GrayImage small = f < 1 ? Pyramid.Area(gray, Math.Max(1, (int)(w * f)), Math.Max(1, (int)(h * f))) : gray;
        var (_, bw) = Cv.Threshold(small, 0, 255, ThresholdType.BinaryInv, otsu: true);
        int n = bw.Width * bw.Height;
        var ysl = new List<double>();
        var xsl = new List<double>();
        for (int i = 0; i < n; i++)
        {
            if (bw.Pixels[i] != 0)
            {
                ysl.Add(i / bw.Width);
                xsl.Add(i % bw.Width);
            }
        }

        if (ysl.Count < 2000 || ysl.Count > 0.4 * n) return (gray, 0.0);
        double[] ys = [.. ysl], xs = [.. xsl];
        if (ys.Length > DeskewCap)
        {
            long[] k = NpDet.ChoiceSeed0(ys.Length, DeskewCap);
            ys = [.. k.Select(i => ysl[(int)i])];
            xs = [.. k.Select(i => xsl[(int)i])];
        }

        int hh = (bw.Height * 2) + bw.Width;
        double s0 = SkewScore(ys, xs, 0.0, hh);
        double[] grid = NpDet.Arange(-5.0, 5.01, 0.25);
        double best = grid[ArgMax(grid.Select(a => SkewScore(ys, xs, a, hh)).ToArray())];
        double[] fine = NpDet.Arange(best - 0.25, best + 0.251, 0.05);
        double[] sf = [.. fine.Select(a => SkewScore(ys, xs, a, hh))];
        int bi = ArgMax(sf);
        best = fine[bi];
        double sb = sf.Max();
        if (Math.Abs(best) < DeskewMin || sb < DeskewGain * s0) return (gray, 0.0);
        double[] m = Cv.GetRotationMatrix2D(w / 2.0, h / 2.0, best, 1.0);
        return (Cv.WarpAffineReplicate(gray, m), best);
    }

    private static int ArgMax(double[] v)
    {
        int k = 0;
        for (int i = 1; i < v.Length; i++)
        {
            if (v[i] > v[k]) k = i;
        }

        return k;
    }

    /// <summary><c>_longest_run(row)</c>: the longest run of true values.</summary>
    public static int LongestRun(ReadOnlySpan<bool> row)
    {
        int best = 0;
        for (int i = 0; i < row.Length;)
        {
            if (!row[i])
            {
                i++;
                continue;
            }

            int j = i;
            while (j < row.Length && row[j]) j++;
            best = Math.Max(best, j - i);
            i = j;
        }

        return best;
    }

    /// <summary>
    /// <c>_math_pieces(ink, lines)</c>: a display box holding several equations → pieces (x0, y0, x1, y1) in box pixels
    /// (at least two), else none. Columns are full-height empty column runs at least 1.5 line heights wide; rows inside
    /// a column are the OCR lines clustered by vertical overlap, cut at the ink profile's minimum between clusters when
    /// it is low enough and no long horizontal run or tall glyph spans the cut.
    /// </summary>
    public static List<(int X0, int Y0, int X1, int Y1)> MathPieces(FloatImage ink, IReadOnlyList<(double X0, double Y0, double X1, double Y1)> lines)
    {
        int h = ink.Height, w = ink.Width;
        if (h < 12 || w < 12 || lines.Count < 2) return [];
        var b = new bool[h * w];
        for (int i = 0; i < b.Length; i++) b[i] = ink.Data[i] > 0.5f;
        double mh = Core.FastNp.Median(lines.Select(l => l.Y1 - l.Y0).ToArray());
        if (mh < 4) return [];
        var colink = new bool[w];
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++) colink[x] |= b[(y * w) + x];
        }

        var cuts = new List<(int, int)>();
        for (int x = 0; x < w;)
        {
            if (!colink[x])
            {
                int s0 = x;
                while (x < w && !colink[x]) x++;
                if (s0 > 0 && x < w && x - s0 >= Math.Max(1.5 * mh, 0.04 * w)) cuts.Add((s0, x));
            }
            else
            {
                x++;
            }
        }

        var cols = new List<(int, int)>();
        int prev = 0;
        foreach (var (s0, e0) in cuts)
        {
            cols.Add((prev, s0));
            prev = e0;
        }

        cols.Add((prev, w));
        var pieces = new List<(int, int, int, int)>();
        foreach (var (c0, c1) in cols)
        {
            int sw = c1 - c0;
            bool Sub(int y, int x) => b[(y * w) + c0 + x];
            var ls = lines.Where(l => c0 <= (l.X0 + l.X1) / 2 && (l.X0 + l.X1) / 2 < c1).OrderBy(l => (l.Y0 + l.Y1) / 2).ToList();
            var clusters = new List<(double T0, double T1)>();
            foreach (var l in ls)
            {
                if (clusters.Count > 0)
                {
                    var (t0, t1) = clusters[^1];
                    double ov = Math.Min(t1, l.Y1) - Math.Max(t0, l.Y0);
                    if (ov > 0.5 * Math.Min(t1 - t0, l.Y1 - l.Y0))
                    {
                        clusters[^1] = (Math.Min(t0, l.Y0), Math.Max(t1, l.Y1));
                        continue;
                    }
                }

                clusters.Add((l.Y0, l.Y1));
            }

            // np.convolve(sub.sum(1).astype(float32), ones(3, float32) / 3, mode="same"): each output a dot product in order.
            var rowSum = new float[h];
            for (int y = 0; y < h; y++)
            {
                int s = 0;
                for (int x = 0; x < sw; x++) s += Sub(y, x) ? 1 : 0;
                rowSum[y] = s;
            }

            const float Third = 1f / 3f;
            var prof = new float[h];
            for (int y = 0; y < h; y++)
            {
                float acc = 0f;
                for (int k = y - 1; k <= y + 1; k++)
                {
                    if (k >= 0 && k < h) acc += rowSum[k] * Third;
                }

                prof[y] = acc;
            }

            var bounds = new List<int> { 0 };
            var tall = new List<(int, int)>();
            if (clusters.Count >= 2)
            {
                var subImg = new GrayImage(sw, h);
                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < sw; x++) subImg.Pixels[(y * sw) + x] = Sub(y, x) ? (byte)1 : (byte)0;
                }

                ConnectedComponents.Result cc = Cv.ConnectedComponentsWithStats(subImg, 8);
                for (int i = 1; i < cc.Count; i++)
                {
                    if (cc.Stats[i].Height >= 1.2 * mh) tall.Add((cc.Stats[i].Top, cc.Stats[i].Top + cc.Stats[i].Height));
                }

                double peak = Core.FastNp.Median(clusters.Select(t =>
                {
                    int a = Math.Max(0, (int)t.T0), e = Math.Max((int)t.T0 + 1, (int)t.T1);
                    (a, e) = Detect.SliceBounds(a, e, h);
                    float mx = float.NegativeInfinity;
                    for (int y = a; y < e; y++) mx = Math.Max(mx, prof[y]);
                    return mx;
                }).ToArray());
                for (int k = 0; k + 1 < clusters.Count; k++)
                {
                    var (a0, a1) = clusters[k];
                    var (b0, b1) = clusters[k + 1];
                    int ca = (int)Math.Max(0, (a0 + a1) / 2), cb = (int)Math.Min(h, (b0 + b1) / 2);
                    if (cb - ca < 3) continue;
                    int cut = ca;
                    for (int y = ca + 1; y < cb; y++)
                    {
                        if (prof[y] < prof[cut]) cut = y;
                    }

                    if (prof[cut] > (float)(0.35 * peak)) continue;   // float32 vs a Python float: narrowed (NEP 50)
                    int longest = 0;
                    var row = new bool[sw];
                    for (int y = ca; y < cb; y++)
                    {
                        for (int x = 0; x < sw; x++) row[x] = Sub(y, x);
                        longest = Math.Max(longest, LongestRun(row));
                    }

                    if (longest >= 1.2 * mh) continue;
                    if (tall.Any(t => t.Item1 <= ca && t.Item2 >= cb)) continue;
                    bounds.Add(cut);
                }
            }

            bounds.Add(h);
            for (int k = 0; k + 1 < bounds.Count; k++)
            {
                int r0 = bounds[k], r1 = bounds[k + 1];
                int yFirst = -1, yLast = -1, xFirst = int.MaxValue, xLast = -1;
                for (int y = r0; y < r1; y++)
                {
                    for (int x = 0; x < sw; x++)
                    {
                        if (!Sub(y, x)) continue;
                        if (yFirst < 0) yFirst = y;
                        yLast = y;
                        xFirst = Math.Min(xFirst, x);
                        xLast = Math.Max(xLast, x);
                    }
                }

                if (yFirst < 0 || yLast - yFirst < 3) continue;
                pieces.Add((c0 + xFirst, yFirst, c0 + xLast + 1, yLast + 1));
            }
        }

        return pieces.Count >= 2 ? pieces : [];
    }
}
