using NanoOcr.Imaging;

namespace NanoOcr.Tests;

/// <summary>
/// The run-based <see cref="ConnectedComponents.WithStats"/> against the pixel-by-pixel labelling it replaced (kept here
/// as the oracle; it is the one <c>ImagingParityTests</c> pinned to OpenCV): labels, stats and centroids, the
/// background's included, on random masks of every density and on edge shapes.
/// </summary>
public sealed class ConnectedComponentsTests
{
    [Fact]
    public void RunsEqualPixels()
    {
        var rng = new Random(7);
        int cases = 0;
        foreach (double density in new[] { 0.0, 0.02, 0.1, 0.3, 0.5, 0.7, 0.95, 1.0 })
        {
            for (int t = 0; t < 25; t++)
            {
                int w = rng.Next(1, 70), h = rng.Next(1, 50);
                var m = new byte[w * h];
                bool blobs = t % 2 == 0;
                for (int i = 0; i < m.Length; i++) m[i] = rng.NextDouble() < density ? (byte)(blobs ? 255 : 1) : (byte)0;
                foreach (int conn in new[] { 4, 8 })
                {
                    var a = ConnectedComponents.WithStats(m, w, h, conn);
                    var b = Naive(m, w, h, conn);
                    Assert.Equal(b.Count, a.Count);
                    Assert.Equal(b.Labels, a.Labels);
                    Assert.Equal(b.Stats, a.Stats);
                    for (int l = 0; l < a.Count; l++)
                    {
                        Assert.Equal(b.Centroids[l].X, a.Centroids[l].X);
                        Assert.Equal(b.Centroids[l].Y, a.Centroids[l].Y);
                    }

                    cases++;
                }
            }
        }

        Assert.Equal(400, cases);
    }

    /// <summary>The pixel-by-pixel labelling (the implementation before the run-based one).</summary>
    private static ConnectedComponents.Result Naive(ReadOnlySpan<byte> image, int w, int h, int connectivity)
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

        var stats = new ConnectedComponents.Stats[count];
        var cen = new (double, double)[count];
        for (int l = 0; l < count; l++)
        {
            stats[l] = area[l] == 0
                ? new ConnectedComponents.Stats(0, 0, 0, 0, 0)
                : new ConnectedComponents.Stats(minX[l], minY[l], maxX[l] - minX[l] + 1, maxY[l] - minY[l] + 1, area[l]);
            cen[l] = area[l] == 0 ? (double.NaN, double.NaN) : (sx[l] / (double)area[l], sy[l] / (double)area[l]);
        }

        return new ConnectedComponents.Result(count, labels, stats, cen);
    }
}
