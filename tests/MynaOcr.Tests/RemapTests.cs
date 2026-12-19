using MynaOcr.Imaging;

namespace MynaOcr.Tests;

/// <summary><see cref="Cv.RemapWholeColumns"/> (the straightened strip) against <see cref="Cv.Remap"/> over the same maps,
/// strips that leave the image on every side included; and the interleaved histogram against a plain count.</summary>
public sealed class RemapTests
{
    [Fact]
    public void WholeColumnsEqualsRemap()
    {
        var rng = new Random(3);
        for (int t = 0; t < 200; t++)
        {
            int w = rng.Next(1, 60), h = rng.Next(1, 40);
            var img = new GrayImage(w, h);
            rng.NextBytes(img.Pixels);
            int n = rng.Next(1, 80), half = rng.Next(0, 12);
            int x0 = rng.Next(-20, w + 5);
            var xs = new float[n];
            var yc = new float[n];
            for (int i = 0; i < n; i++)
            {
                xs[i] = x0 + i;
                yc[i] = (float)((rng.NextDouble() * (h + 20)) - 10);
            }

            int rows = (2 * half) + 1;
            var mapx = new float[rows * n];
            var mapy = new float[rows * n];
            for (int r = 0; r < rows; r++)
            {
                float dy = -half + r;
                for (int i = 0; i < n; i++)
                {
                    mapx[(r * n) + i] = xs[i];
                    mapy[(r * n) + i] = yc[i] + dy;
                }
            }

            byte border = (byte)rng.Next(256);
            Assert.Equal(Cv.Remap(img, mapx, mapy, n, rows, border).Pixels, Cv.RemapWholeColumns(img, xs, yc, half, border).Pixels);
        }
    }

    [Fact]
    public void HistogramCounts()
    {
        var rng = new Random(5);
        foreach (int len in new[] { 0, 1, 3, 4, 7, 1000, 4097 })
        {
            var px = new byte[len];
            rng.NextBytes(px);
            if (len > 10) px.AsSpan(0, len / 2).Fill(7);
            var want = new long[256];
            foreach (byte b in px) want[b]++;
            var got = new long[256];
            Crop.Histogram(px, got);
            Assert.Equal(want, got);
        }
    }
}

/// <summary>The run-based horizontal opening of the rules pass against <see cref="Cv.MorphologyEx"/>.</summary>
public sealed class RulesOpenTests
{
    [Fact]
    public void OpenRowsEqualsMorphology()
    {
        var rng = new Random(11);
        for (int t = 0; t < 300; t++)
        {
            int w = rng.Next(1, 90), h = rng.Next(1, 6), k = rng.Next(1, 40);
            double density = rng.NextDouble();
            var m = new GrayImage(w, h);
            for (int i = 0; i < w * h; i++) m.Pixels[i] = rng.NextDouble() < density ? (byte)1 : (byte)0;
            Assert.Equal(Cv.MorphologyEx(m, MorphOp.Open, k, 1).Pixels, Rules.OpenRows(m, k).Pixels);
        }
    }
}
