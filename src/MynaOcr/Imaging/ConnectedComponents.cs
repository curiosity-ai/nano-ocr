namespace MynaOcr.Imaging;

/// <summary>
/// <c>cv2.connectedComponents</c> / <c>cv2.connectedComponentsWithStats</c> (OpenCV 4.14, <c>CCL_DEFAULT</c>) with the
/// labels OpenCV gives. The label of a component is fixed by the order in which OpenCV's scan first meets it:
/// <list type="bullet">
/// <item>4-connectivity (Spaghetti4C, pixel by pixel): raster order of each component's first pixel;</item>
/// <item>8-connectivity (Spaghetti, 2×2 blocks, two rows at a time): raster order of the first 2×2 block
/// (<c>(y / 2, x / 2)</c>) holding a pixel of the component. All pixels of a block are 8-connected, so a block holds
/// one component and the order is total.</item>
/// </list>
/// The pinned fixtures compare labels, stats and centroids with cv2's on corpus masks and random ones.
/// </summary>
public static class ConnectedComponents
{
    /// <summary>Statistics of one component (<c>CC_STAT_LEFT, TOP, WIDTH, HEIGHT, AREA</c>).</summary>
    public readonly record struct Stats(int Left, int Top, int Width, int Height, int Area);

    /// <summary>The result: <c>n</c> labels (0 = background), the label image, per-label stats and centroids.</summary>
    public sealed record Result(int Count, int[] Labels, Stats[] Stats, (double X, double Y)[] Centroids);

    /// <summary>4-connected labelling of a bool mask (labels and stats, as before).</summary>
    public static (int[] Labels, Stats[] Stats) Label(ReadOnlySpan<bool> mask, int w, int h)
    {
        var m = new byte[w * h];
        for (int i = 0; i < m.Length; i++)
        {
            m[i] = mask[i] ? (byte)1 : (byte)0;
        }

        Result r = WithStats(m, w, h, 4);
        return (r.Labels, r.Stats);
    }

    /// <summary><c>cv2.connectedComponentsWithStats(image, connectivity=4|8)</c>: nonzero pixels are foreground.</summary>
    /// <remarks>
    /// Labelled by runs: each row's runs of foreground (found with vector searches) are joined to the runs of the row
    /// above that they touch, the components ordered by OpenCV's first-meeting key, and the stats summed per run; the
    /// background's from the totals. The same labels, stats and centroids as labelling pixel by pixel.
    /// </remarks>
    public static Result WithStats(ReadOnlySpan<byte> image, int w, int h, int connectivity)
    {
        if (connectivity is not (4 or 8))
        {
            throw new ArgumentOutOfRangeException(nameof(connectivity));
        }

        int n = w * h;
        int reach = connectivity == 8 ? 1 : 0;

        // runs: row, [x0, x1), provisional label
        var ry = new List<int>();
        var rx0 = new List<int>();
        var rx1 = new List<int>();
        var rl = new List<int>();
        int[] parent = new int[64];
        int labelsUsed = 1;   // label 0: background
        int minYb = int.MaxValue, maxYb = -1, minXb = int.MaxValue, maxXb = -1;   // the background's box

        int Find(int x)
        {
            while (parent[x] != x)
            {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }

            return x;
        }

        int prevStart = 0, prevEnd = 0;   // the previous row's runs: [prevStart, prevEnd)
        for (int y = 0; y < h; y++)
        {
            ReadOnlySpan<byte> row = image.Slice(y * w, w);
            int rowStart = rl.Count;
            int x = 0;
            int p = prevStart;
            int firstZero = -1, lastZero = -1;
            while (x < w)
            {
                int s0 = row[x..].IndexOfAnyExcept((byte)0);
                if (s0 < 0)
                {
                    if (firstZero < 0) firstZero = x;
                    lastZero = w - 1;
                    break;
                }

                s0 += x;
                if (s0 > x)
                {
                    if (firstZero < 0) firstZero = x;
                    lastZero = s0 - 1;
                }

                int e = row[s0..].IndexOf((byte)0);
                int s1 = e < 0 ? w : s0 + e;
                int l = 0;

                // runs above that touch [s0 - reach, s1 + reach)
                while (p < prevEnd && rx1[p] + reach <= s0) p++;
                for (int q = p; q < prevEnd && rx0[q] < s1 + reach; q++)
                {
                    int a = Find(rl[q]);
                    if (l == 0)
                    {
                        l = a;
                    }
                    else
                    {
                        int b = Find(l);
                        if (a != b)
                        {
                            if (a < b) parent[b] = a;
                            else parent[a] = b;
                        }
                    }
                }

                if (l == 0)
                {
                    if (labelsUsed == parent.Length) Array.Resize(ref parent, parent.Length * 2);
                    l = labelsUsed;
                    parent[l] = l;
                    labelsUsed++;
                }

                ry.Add(y);
                rx0.Add(s0);
                rx1.Add(s1);
                rl.Add(l);
                x = s1;
            }

            if (firstZero >= 0)
            {
                if (minYb == int.MaxValue) minYb = y;
                maxYb = y;
                minXb = Math.Min(minXb, firstZero);
                maxXb = Math.Max(maxXb, lastZero);
            }

            prevStart = rowStart;
            prevEnd = rl.Count;
        }

        // Order the roots by OpenCV's first-meeting key.
        var key = new long[labelsUsed];
        Array.Fill(key, long.MaxValue);
        int bw = (w + 1) / 2;
        int runs = rl.Count;
        var root = new int[runs];
        for (int i = 0; i < runs; i++)
        {
            int r = root[i] = Find(rl[i]);
            long k = connectivity == 4 ? (ry[i] * (long)w) + rx0[i] : ((ry[i] / 2) * (long)bw) + (rx0[i] / 2);
            if (k < key[r]) key[r] = k;
        }

        var rootList = new List<int>();
        for (int i = 1; i < labelsUsed; i++)
        {
            if (Find(i) == i) rootList.Add(i);
        }

        rootList.Sort((a, b) => key[a].CompareTo(key[b]));
        var final = new int[labelsUsed];
        for (int i = 0; i < rootList.Count; i++) final[rootList[i]] = i + 1;

        int count = rootList.Count + 1;
        var minX = new int[count];
        var minY = new int[count];
        var maxX = new int[count];
        var maxY = new int[count];
        var area = new long[count];
        var sx = new long[count];
        var sy = new long[count];
        Array.Fill(minX, int.MaxValue);
        Array.Fill(minY, int.MaxValue);
        Array.Fill(maxX, -1);
        Array.Fill(maxY, -1);
        var labels = new int[n];
        long fgArea = 0, fgSx = 0, fgSy = 0;
        for (int i = 0; i < runs; i++)
        {
            int l = final[root[i]];
            int y = ry[i], x0 = rx0[i], x1 = rx1[i];
            labels.AsSpan((y * w) + x0, x1 - x0).Fill(l);
            long len = x1 - x0;
            long sumX = ((long)x0 + x1 - 1) * len / 2;
            area[l] += len;
            sx[l] += sumX;
            sy[l] += y * len;
            fgArea += len;
            fgSx += sumX;
            fgSy += y * len;
            if (x0 < minX[l]) minX[l] = x0;
            if (x1 - 1 > maxX[l]) maxX[l] = x1 - 1;
            if (y < minY[l]) minY[l] = y;
            if (y > maxY[l]) maxY[l] = y;
        }

        area[0] = n - fgArea;
        sx[0] = (h * ((long)w * (w - 1) / 2)) - fgSx;
        sy[0] = (w * ((long)h * (h - 1) / 2)) - fgSy;
        (minX[0], maxX[0], minY[0], maxY[0]) = (minXb, maxXb, minYb, maxYb);

        var stats = new Stats[count];
        var cen = new (double, double)[count];
        for (int l = 0; l < count; l++)
        {
            stats[l] = area[l] == 0
                ? new Stats(0, 0, 0, 0, 0)
                : new Stats(minX[l], minY[l], maxX[l] - minX[l] + 1, maxY[l] - minY[l] + 1, (int)area[l]);
            cen[l] = area[l] == 0 ? (double.NaN, double.NaN) : (sx[l] / (double)area[l], sy[l] / (double)area[l]);
        }

        return new Result(count, labels, stats, cen);
    }
}
