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
    public static Result WithStats(ReadOnlySpan<byte> image, int w, int h, int connectivity)
    {
        if (connectivity is not (4 or 8))
        {
            throw new ArgumentOutOfRangeException(nameof(connectivity));
        }

        int n = w * h;
        var labels = new int[n];
        var parent = new List<int> { 0 };

        int Find(int x)
        {
            while (parent[x] != x)
            {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }

            return x;
        }

        void Union(int a, int b)
        {
            a = Find(a);
            b = Find(b);
            if (a != b)
            {
                if (a < b)
                {
                    parent[b] = a;
                }
                else
                {
                    parent[a] = b;
                }
            }
        }

        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            for (int x = 0; x < w; x++)
            {
                if (image[row + x] == 0)
                {
                    continue;
                }

                int l = 0;
                if (x > 0 && labels[row + x - 1] != 0)
                {
                    l = labels[row + x - 1];
                }

                if (y > 0)
                {
                    int up = row - w + x;
                    if (labels[up] != 0)
                    {
                        if (l == 0) l = labels[up];
                        else Union(l, labels[up]);
                    }

                    if (connectivity == 8)
                    {
                        if (x > 0 && labels[up - 1] != 0)
                        {
                            if (l == 0) l = labels[up - 1];
                            else Union(l, labels[up - 1]);
                        }

                        if (x + 1 < w && labels[up + 1] != 0)
                        {
                            if (l == 0) l = labels[up + 1];
                            else Union(l, labels[up + 1]);
                        }
                    }
                }

                if (l == 0)
                {
                    l = parent.Count;
                    parent.Add(l);
                }

                labels[row + x] = l;
            }
        }

        // Order the roots by OpenCV's first-meeting key.
        int roots = 0;
        var key = new long[parent.Count];
        Array.Fill(key, long.MaxValue);
        int bw = (w + 1) / 2;
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int l = labels[(y * w) + x];
                if (l == 0)
                {
                    continue;
                }

                int r = Find(l);
                long k = connectivity == 4 ? (y * (long)w) + x : ((y / 2) * (long)bw) + (x / 2);
                if (k < key[r])
                {
                    key[r] = k;
                }
            }
        }

        var rootList = new List<int>();
        for (int i = 1; i < parent.Count; i++)
        {
            if (Find(i) == i)
            {
                rootList.Add(i);
                roots++;
            }
        }

        rootList.Sort((a, b) => key[a].CompareTo(key[b]));
        var final = new int[parent.Count];
        for (int i = 0; i < rootList.Count; i++)
        {
            final[rootList[i]] = i + 1;
        }

        int count = roots + 1;
        var minX = new int[count];
        var minY = new int[count];
        var maxX = new int[count];
        var maxY = new int[count];
        var area = new int[count];
        var sx = new long[count];
        var sy = new long[count];
        Array.Fill(minX, int.MaxValue);
        Array.Fill(minY, int.MaxValue);
        Array.Fill(maxX, -1);
        Array.Fill(maxY, -1);
        for (int y = 0; y < h; y++)
        {
            int row = y * w;
            for (int x = 0; x < w; x++)
            {
                int l = labels[row + x];
                if (l != 0)
                {
                    l = final[Find(l)];
                    labels[row + x] = l;
                }

                area[l]++;
                sx[l] += x;
                sy[l] += y;
                if (x < minX[l]) minX[l] = x;
                if (x > maxX[l]) maxX[l] = x;
                if (y < minY[l]) minY[l] = y;
                if (y > maxY[l]) maxY[l] = y;
            }
        }

        var stats = new Stats[count];
        var cen = new (double, double)[count];
        for (int l = 0; l < count; l++)
        {
            stats[l] = area[l] == 0
                ? new Stats(0, 0, 0, 0, 0)
                : new Stats(minX[l], minY[l], maxX[l] - minX[l] + 1, maxY[l] - minY[l] + 1, area[l]);
            cen[l] = area[l] == 0 ? (double.NaN, double.NaN) : (sx[l] / (double)area[l], sy[l] / (double)area[l]);
        }

        return new Result(count, labels, stats, cen);
    }
}
