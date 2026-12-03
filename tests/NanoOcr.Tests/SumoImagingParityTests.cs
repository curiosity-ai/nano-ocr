using NanoOcr.Imaging;
using Xunit;

namespace NanoOcr.Tests;

/// <summary>
/// The OpenCV operations of the SumoOCR pipeline against <c>cv2</c> 5.1 (the wheels the Python
/// package runs on), from <c>tools/reference/dump_sumo.py --what imaging</c>: every byte, point and
/// float compared exactly. Skipped when the dump is absent.
/// </summary>
public class SumoImagingParityTests(ITestOutputHelper output)
{
    private static readonly Lazy<Dictionary<string, NpyArray>?> Lazy = new(() =>
    {
        string path = Path.Combine(SumoLayerParityTests.Dir, "imaging", "imaging.npz");
        return File.Exists(path) ? Npz.LoadRaw(path) : null;
    });

    private static Dictionary<string, NpyArray> Data
    {
        get
        {
            Assert.SkipUnless(Lazy.Value is not null, "Reference dump missing; run tools/reference/dump_sumo.py --what imaging.");
            return Lazy.Value!;
        }
    }

    private static IEnumerable<string> Keys(string prefix) =>
        Data.Keys.Where(k => k.StartsWith(prefix, StringComparison.Ordinal)).Select(k => k[prefix.Length..]).OrderBy(k => k, StringComparer.Ordinal);

    private static List<PointI[]> Contours(string prefix, string k)
    {
        int[] pts = Data[$"{prefix}.cnt.{k}"].Ints();
        int[] len = Data[$"{prefix}.cntlen.{k}"].Ints();
        var list = new List<PointI[]>();
        int at = 0;
        foreach (int n in len)
        {
            var c = new PointI[n];
            for (int i = 0; i < n; i++, at++)
            {
                c[i] = new PointI(pts[at * 2], pts[(at * 2) + 1]);
            }

            list.Add(c);
        }

        return list;
    }

    [Fact]
    public void DilateMatchesOpenCv()
    {
        foreach (string k in Keys("db.bits."))
        {
            NpyArray bits = Data["db.bits." + k];
            int h = bits.Shape[0], w = bits.Shape[1];
            var got = new byte[w * h];
            CvContours.Dilate2x2(bits.Bytes(), got, w, h);
            Assert.Equal(Data["db.dil." + k].Bytes(), got);
        }
    }

    [Fact]
    public void FindContoursMatchesOpenCv()
    {
        int total = 0;
        foreach ((string prefix, string image) in new[] { ("db", "dil"), ("blob", "img") })
        {
            foreach (string k in Keys($"{prefix}.{image}."))
            {
                NpyArray img = Data[$"{prefix}.{image}.{k}"];
                List<PointI[]> got = CvContours.FindList(img.Bytes(), img.Shape[1], img.Shape[0]);
                List<PointI[]> want = Contours(prefix, k);
                Assert.Equal(want.Count, got.Count);
                for (int i = 0; i < want.Count; i++)
                {
                    Assert.True(want[i].SequenceEqual(got[i]), $"{prefix} {k}: contour {i} differs");
                }

                total += want.Count;
            }
        }

        output.WriteLine($"{total} contours identical");
    }

    [Fact]
    public void MinAreaRectAndBoxPointsMatchOpenCv()
    {
        int total = 0;
        foreach (string prefix in new[] { "db", "blob" })
        {
            foreach (string k in Keys($"{prefix}.cntlen."))
            {
                List<PointI[]> contours = Contours(prefix, k);
                float[] rects = Data[$"{prefix}.rect.{k}"].Floats();
                float[]? boxes = prefix == "db" ? Data[$"db.box.{k}"].Floats() : null;
                for (int i = 0; i < contours.Count; i++)
                {
                    RotatedRect r = CvGeometry.MinAreaRect(contours[i]);
                    float[] got = [r.CenterX, r.CenterY, r.Width, r.Height, r.Angle];
                    Assert.True(got.SequenceEqual(rects.AsSpan(i * 5, 5).ToArray()), $"{prefix} {k} rect {i}: {string.Join(",", got)} vs {string.Join(",", rects.AsSpan(i * 5, 5).ToArray())}");
                    if (boxes is not null)
                    {
                        PointF[] b = CvGeometry.BoxPoints(r);
                        for (int j = 0; j < 4; j++)
                        {
                            Assert.Equal(boxes[(i * 8) + (j * 2)], b[j].X);
                            Assert.Equal(boxes[(i * 8) + (j * 2) + 1], b[j].Y);
                        }
                    }

                    total++;
                }
            }
        }

        output.WriteLine($"{total} rectangles identical");
    }

    [Fact]
    public void FillPolyMatchesOpenCv()
    {
        int[] pts = Data["poly.pts"].Ints();
        int[] sizes = Data["poly.size"].Ints();
        byte[] masks = Data["poly.mask"].Bytes();
        int at = 0;
        for (int i = 0; i < sizes.Length / 2; i++)
        {
            int w = sizes[i * 2], h = sizes[(i * 2) + 1];
            var quad = new PointI[4];
            for (int j = 0; j < 4; j++)
            {
                quad[j] = new PointI(pts[(i * 8) + (j * 2)], pts[(i * 8) + (j * 2) + 1]);
            }

            var mask = new byte[w * h];
            CvDraw.FillPoly(mask, w, h, quad, 1);
            Assert.True(masks.AsSpan(at, w * h).SequenceEqual(mask), $"polygon {i} ({w}x{h}) differs");
            at += w * h;
        }
    }

    /// <summary>The DB box score: the mask of the box points and the masked mean of the map.</summary>
    [Fact]
    public void BoxScoresMatchOpenCv()
    {
        int total = 0;
        foreach (string k in Keys("db.prob."))
        {
            NpyArray probA = Data["db.prob." + k];
            float[] prob = probA.Floats();
            int H = probA.Shape[0], W = probA.Shape[1];
            float[] boxes = Data["db.box." + k].Floats();
            double[] scores = Data["db.score." + k].Doubles();
            int[] areas = Data["db.maskarea." + k].Ints();
            for (int i = 0; i < scores.Length; i++)
            {
                var b = new PointF[4];
                for (int j = 0; j < 4; j++)
                {
                    b[j] = new PointF(boxes[(i * 8) + (j * 2)], boxes[(i * 8) + (j * 2) + 1]);
                }

                (double score, int area) = Score(prob, W, H, b);
                Assert.Equal(areas[i], area);
                Assert.True(Math.Abs(score - scores[i]) <= 1e-12, $"{k} box {i}: {score} vs {scores[i]}");
                total++;
            }
        }

        output.WriteLine($"{total} box scores identical");
    }

    internal static (double Score, int Area) Score(float[] prob, int w, int h, PointF[] pts)
    {
        float minX = pts.Min(p => p.X), maxX = pts.Max(p => p.X), minY = pts.Min(p => p.Y), maxY = pts.Max(p => p.Y);
        int xmin = Math.Clamp((int)MathF.Floor(minX), 0, w - 1), xmax = Math.Clamp((int)MathF.Ceiling(maxX), 0, w - 1);
        int ymin = Math.Clamp((int)MathF.Floor(minY), 0, h - 1), ymax = Math.Clamp((int)MathF.Ceiling(maxY), 0, h - 1);
        int mw = xmax - xmin + 1, mh = ymax - ymin + 1;
        var mask = new byte[mw * mh];
        var q = new PointI[4];
        for (int j = 0; j < 4; j++)
        {
            q[j] = new PointI((int)(pts[j].X - xmin), (int)(pts[j].Y - ymin));
        }

        CvDraw.FillPoly(mask, mw, mh, q, 1);
        return (CvDraw.MeanMasked(prob, w, xmin, ymin, mw, mh, mask), mask.Count(v => v != 0));
    }

    private static BgrImage Image(NpyArray a) => new(a.Shape[1], a.Shape[0], a.Bytes());

    [Fact]
    public void PerspectiveTransformMatchesOpenCv()
    {
        int n = Data["warp.count"].Ints()[0];
        for (int k = 0; k < n; k++)
        {
            float[] q = Data[$"warp.quad.{k}"].Floats();
            int[] size = Data[$"warp.size.{k}"].Ints();
            PointF[] src = [new(q[0], q[1]), new(q[2], q[3]), new(q[4], q[5]), new(q[6], q[7])];
            PointF[] dst = [new(0, 0), new(size[0], 0), new(size[0], size[1]), new(0, size[1])];
            Assert.Equal(Data[$"warp.m.{k}"].Doubles(), CvGeometry.PerspectiveTransform(src, dst));
        }
    }

    /// <summary>
    /// Cubic is OpenCV's own kernel and matches every byte. Linear runs in Intel IPP, whose kernel is
    /// closed: the measured model (<see cref="CvWarpPerspective"/>) matches all of 11 million bytes of
    /// random crops and all but 2 of these 2.8 million (two pixels of the invoice's crops that land
    /// within 0.003 of a rounding tie, each one level off), so linear allows one byte in a million.
    /// </summary>
    [Theory]
    [InlineData("lin")]
    [InlineData("cub")]
    public void WarpPerspectiveMatchesOpenCv(string kind)
    {
        int n = Data["warp.count"].Ints()[0];
        long bytes = 0, diff = 0;
        int maxd = 0;
        for (int k = 0; k < n; k++)
        {
            BgrImage src = Image(Data[$"warp.src.{k}"]);
            double[] m = Data[$"warp.m.{k}"].Doubles();
            int[] size = Data[$"warp.size.{k}"].Ints();
            BgrImage got = kind == "lin" ? CvWarpPerspective.Linear(src, m, size[0], size[1]) : CvWarpPerspective.Cubic(src, m, size[0], size[1]);
            byte[] want = Data[$"warp.{kind}.{k}"].Bytes();
            for (int i = 0; i < want.Length; i++)
            {
                int d = Math.Abs(want[i] - got.Pixels[i]);
                diff += d != 0 ? 1 : 0;
                maxd = Math.Max(maxd, d);
            }

            bytes += want.Length;
        }

        output.WriteLine($"{kind}: {diff} of {bytes} bytes differ over {n} crops (max {maxd})");
        Assert.True(kind == "lin" ? diff <= bytes / 1_000_000 && maxd <= 1 : diff == 0, $"{diff} bytes differ (max {maxd})");
    }

    [Theory]
    [InlineData("lin")]
    [InlineData("area")]
    public void ColorResizeMatchesOpenCv(string kind)
    {
        foreach (string k in Keys("rs.src."))
        {
            BgrImage src = Image(Data["rs.src." + k]);
            NpyArray want = Data[$"rs.{kind}.{k}"];
            BgrImage got = CvResize.Resize(src, want.Shape[1], want.Shape[0], kind == "lin" ? Interpolation.Linear : Interpolation.Area);
            Assert.True(want.Bytes().AsSpan().SequenceEqual(got.Pixels), $"resize {kind} {k}");
        }
    }

    /// <summary>
    /// <c>resize(INTER_CUBIC)</c> to the line height (<c>read_line</c>): OpenCV's own kernel byte for
    /// byte; IPP, which the wheels run for 8-bit cubic resizes, within one level.
    /// </summary>
    [Fact]
    public void CubicResizeMatchesOpenCv()
    {
        long bytes = 0, ippDiff = 0;
        foreach (string k in Keys("cub.src."))
        {
            NpyArray src = Data["cub.src." + k];
            NpyArray want = Data["cub.cv." + k];
            int cn = src.Shape.Length == 3 ? 3 : 1;
            byte[] got = CvResize.Cubic(src.Bytes(), src.Shape[1], src.Shape[0], cn, want.Shape[1], want.Shape[0]);
            Assert.True(want.Bytes().AsSpan().SequenceEqual(got), $"cubic {k} ({src.Shape[1]}x{src.Shape[0]}x{cn} -> {want.Shape[1]}x{want.Shape[0]})");
            byte[] ipp = Data["cub.ipp." + k].Bytes();
            for (int i = 0; i < ipp.Length; i++)
            {
                int e = Math.Abs(ipp[i] - got[i]);
                Assert.True(e <= 1, $"cubic {k}: IPP differs by {e}");
                ippDiff += e;
            }

            bytes += ipp.Length;
        }

        output.WriteLine($"cubic: OpenCV's kernel identical; IPP differs on {ippDiff} of {bytes} bytes, by one");
    }

    [Fact]
    public void BlobMatchesOpenCv()
    {
        BgrImage page = BgrImage.Read(Path.Combine(TestData.Documents, "sumo", "invoice.png"));
        int[] size = Data["blob.size"].Ints();
        float[] want = Data["blob.out"].Floats();
        BgrImage r = CvResize.Resize(page, size[0], size[1], Interpolation.Linear);
        int plane = size[0] * size[1];
        for (int c = 0; c < 3; c++)
        {
            for (int i = 0; i < plane; i++)
            {
                float v = (r.Pixels[(i * 3) + c] - 127.5f) * (float)(2.0 / 255.0);
                Assert.Equal(want[(c * plane) + i], v);
            }
        }
    }
}
