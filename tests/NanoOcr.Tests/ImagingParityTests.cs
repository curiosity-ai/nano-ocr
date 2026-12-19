using NanoOcr.Imaging;

namespace NanoOcr.Tests;

/// <summary>
/// The OpenCV ports in Imaging/ against the opencv-python-headless 4.14 wheel (tools/reference/dump_imaging.py):
/// every output byte-equal (uint8) or bit-equal (float32), on corpus pages and edge cases.
/// </summary>
public class ImagingParityTests
{
    private static IEnumerable<(string Name, Dictionary<string, NpyArray> A)> Cases(string prefix)
    {
        string dir = TestData.RequireFixture("imaging");
        var files = Directory.GetFiles(dir, prefix + "*.npz").Order().ToList();
        if (files.Count == 0) Assert.Skip($"no imaging/{prefix}* fixtures");
        return files.Select(f => (Path.GetFileNameWithoutExtension(f), NpzRaw.Load(f)));
    }

    internal static GrayImage Gray(NpyArray a) => new(a.Cols, a.Rows, a.Bytes.ToArray());

    internal static FloatImage Float(NpyArray a) => new(a.Cols, a.Rows, a.Floats);

    private static string? DiffBytes(string tag, NpyArray want, GrayImage got)
    {
        if (want.Rows != got.Height || want.Cols != got.Width) return $"{tag}: size {got.Width}x{got.Height}, cv2 {want.Cols}x{want.Rows}";
        byte[] w = want.Bytes;
        int bad = 0, first = -1, worst = 0;
        for (int i = 0; i < w.Length; i++)
        {
            if (w[i] != got.Pixels[i])
            {
                if (bad++ == 0) first = i;
                worst = Math.Max(worst, Math.Abs(w[i] - got.Pixels[i]));
            }
        }

        return bad == 0 ? null : $"{tag}: {bad}/{w.Length} bytes differ (worst {worst}), first at ({first % got.Width},{first / got.Width}): {got.Pixels[first]} vs {w[first]}";
    }

    private static string? DiffFloats(string tag, NpyArray want, FloatImage got)
    {
        if (want.Rows != got.Height || want.Cols != got.Width) return $"{tag}: size {got.Width}x{got.Height}, cv2 {want.Cols}x{want.Rows}";
        float[] w = want.Floats;
        int bad = 0, first = -1;
        for (int i = 0; i < w.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(w[i]) != BitConverter.SingleToInt32Bits(got.Data[i]) && !(float.IsNaN(w[i]) && float.IsNaN(got.Data[i])))
            {
                if (bad++ == 0) first = i;
            }
        }

        return bad == 0 ? null : $"{tag}: {bad}/{w.Length} floats differ, first at {first}: {got.Data[first]:R} vs {w[first]:R}";
    }

    private static void Report(List<string> errors, int cases)
    {
        Assert.True(cases > 0, "no cases");
        Assert.True(errors.Count == 0, $"{errors.Count} differences over {cases} cases:\n" + string.Join("\n", errors.Take(30)));
    }

    [Fact]
    public void ResizeUint8()
    {
        var errors = new List<string>();
        int n = 0;
        string docs = TestData.Documents ?? throw Xunit.Sdk.SkipException.ForSkip("no documents");
        foreach (var (name, a) in Cases("resize_u8_"))
        {
            GrayImage src = a.TryGetValue("src", out var s) ? Gray(s)
                : ImageReader.ReadImage(Path.Combine(docs, string.Join('_', name.Split('_')[2..^1]) + ".png"));
            int[] size = a["size"].Ints;
            errors.Add(DiffBytes(name + " area", a["area"], Cv.Resize(src, size[0], size[1], Interpolation.Area)) ?? "");
            errors.Add(DiffBytes(name + " linear", a["linear"], Cv.Resize(src, size[0], size[1], Interpolation.Linear)) ?? "");
            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }

    [Fact]
    public void ResizeFloat32()
    {
        var errors = new List<string>();
        int n = 0;
        foreach (var (name, a) in Cases("resize_f32_"))
        {
            FloatImage src = Float(a["src"]);
            int[] size = a["size"].Ints;
            errors.Add(DiffFloats(name + " area", a["area"], Cv.Resize(src, size[0], size[1], Interpolation.Area)) ?? "");
            errors.Add(DiffFloats(name + " linear", a["linear"], Cv.Resize(src, size[0], size[1], Interpolation.Linear)) ?? "");
            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }

    [Fact]
    public void Remap()
    {
        var errors = new List<string>();
        int n = 0;
        string docs = TestData.Documents ?? throw Xunit.Sdk.SkipException.ForSkip("no documents");
        GrayImage page = ImageReader.ReadImage(Path.Combine(docs, "page_skewed.png"));
        foreach (var (name, a) in Cases("remap_"))
        {
            GrayImage src = a.TryGetValue("src", out var s) ? Gray(s) : page;
            NpyArray mx = a["mapx"], my = a["mapy"];
            errors.Add(DiffBytes(name, a["dst"], Cv.Remap(src, mx.Floats, my.Floats, mx.Cols, mx.Rows, 255)) ?? "");
            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }

    [Fact]
    public void ThresholdBlurArithmetic()
    {
        var errors = new List<string>();
        int n = 0;
        foreach (var (name, a) in Cases("filter_"))
        {
            GrayImage g = Gray(a["src"]);
            void Check(string k, GrayImage got) => errors.Add(DiffBytes($"{name} {k}", a[k], got) ?? "");
            var (t, b) = Cv.Threshold(g, 0, 255, ThresholdType.Binary, otsu: true);
            var (t2, b2) = Cv.Threshold(g, 0, 255, ThresholdType.BinaryInv, otsu: true);
            if (t != a["otsu"].Scalar || t2 != a["otsu_inv"].Scalar) errors.Add($"{name}: otsu {t}/{t2} vs {a["otsu"].Scalar}/{a["otsu_inv"].Scalar}");
            Check("bin", b);
            Check("bin_inv", b2);
            GrayImage bl = Cv.Blur(g, 31, 31);
            Check("blur31", bl);
            Check("blur5", Cv.Blur(g, 5, 3));
            Check("add20", Cv.Add(g, 20));
            Check("cmp_lt", Cv.CompareLess(Cv.Add(g, 20), bl));
            Check("cmp_s", Cv.CompareLess(g, Math.Min(t, 160)));
            Check("median31", Cv.MedianBlur(g, 31));
            Check("median3", Cv.MedianBlur(g, 3));
            Check("median5", Cv.MedianBlur(g, 5));
            var bl1 = new GrayImage(bl.Width, bl.Height, [.. bl.Pixels.Select(v => Math.Max(v, (byte)1))]);
            Check("divide", Cv.Divide(g, bl1, 255));
            Check("bor", Cv.BitwiseOr(b, bl));
            Check("band", Cv.BitwiseAnd(b, bl));
            Check("bnot", Cv.BitwiseNot(bl));
            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }

    [Fact]
    public void MorphologyAndConnectedComponents()
    {
        var errors = new List<string>();
        int n = 0;
        foreach (var (name, a) in Cases("morph_"))
        {
            GrayImage m = Gray(a["src"]);
            foreach (string k in a.Keys)
            {
                string[] p = k.Split('_');
                if (p[0] is "open" or "close" or "dilate" or "erode")
                {
                    int[] ks = [.. p[1].Split('x').Select(int.Parse)];
                    GrayImage got = p[0] switch
                    {
                        "open" => Cv.MorphologyEx(m, MorphOp.Open, ks[0], ks[1]),
                        "close" => Cv.MorphologyEx(m, MorphOp.Close, ks[0], ks[1]),
                        "dilate" => Cv.Dilate(m, ks[0], ks[1]),
                        _ => Cv.Erode(m, ks[0], ks[1]),
                    };
                    errors.Add(DiffBytes($"{name} {k}", a[k], got) ?? "");
                }
                else if (p[0] is "up" or "down")
                {
                    int d = int.Parse(p[1]);
                    errors.Add(DiffBytes($"{name} {k}", a[k], Cv.Dilate(m, 1, d + 1, 0, p[0] == "up" ? d : 0)) ?? "");
                }
            }

            foreach (int conn in new[] { 4, 8 })
            {
                var r = Cv.ConnectedComponentsWithStats(m, conn);
                if (r.Count != (int)a[$"cc{conn}_n"].Scalar) errors.Add($"{name} cc{conn}: n {r.Count} vs {a[$"cc{conn}_n"].Scalar}");
                if (!r.Labels.SequenceEqual(a[$"cc{conn}_labels"].Ints)) errors.Add($"{name} cc{conn}: labels differ");
                if (!a[$"cc{conn}_labels_plain"].Ints.SequenceEqual(Cv.ConnectedComponents(m, conn).Labels)) errors.Add($"{name} cc{conn}: plain labels differ");
                int[] st = a[$"cc{conn}_stats"].Ints;
                double[] cen = a[$"cc{conn}_centroids"].Doubles;
                for (int l = 1; l < Math.Min(r.Count, st.Length / 5); l++)
                {
                    var s = r.Stats[l];
                    if (s.Left != st[l * 5] || s.Top != st[(l * 5) + 1] || s.Width != st[(l * 5) + 2] || s.Height != st[(l * 5) + 3] || s.Area != st[(l * 5) + 4])
                    {
                        errors.Add($"{name} cc{conn}: stats of {l} differ");
                        break;
                    }

                    if (r.Centroids[l].X != cen[l * 2] || r.Centroids[l].Y != cen[(l * 2) + 1])
                    {
                        errors.Add($"{name} cc{conn}: centroid of {l} {r.Centroids[l]} vs ({cen[l * 2]:R}, {cen[(l * 2) + 1]:R})");
                        break;
                    }
                }

                // The background's stats too (label 0) when it has pixels.
                if (r.Stats[0].Area > 0 && (r.Stats[0].Area != st[4] || r.Stats[0].Left != st[0] || r.Stats[0].Width != st[2]))
                    errors.Add($"{name} cc{conn}: background stats differ");
            }

            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }

    [Fact]
    public void WarpAffine()
    {
        var errors = new List<string>();
        int n = 0;
        string docs = TestData.Documents ?? throw Xunit.Sdk.SkipException.ForSkip("no documents");
        foreach (var (name, a) in Cases("warp_"))
        {
            string[] p = name.Split('_');
            GrayImage g = ImageReader.ReadImage(Path.Combine(docs, string.Join('_', p[1..^1]) + ".png"));
            double ang = double.Parse(p[^1], System.Globalization.CultureInfo.InvariantCulture);
            double[] m = Cv.GetRotationMatrix2D(g.Width / 2.0, g.Height / 2.0, ang, 1.0);
            double[] want = a["M"].Doubles;
            if (!m.SequenceEqual(want)) errors.Add($"{name}: rotation matrix [{string.Join(",", m)}] vs [{string.Join(",", want)}]");
            errors.Add(DiffBytes(name, a["dst"], Cv.WarpAffineReplicate(g, m)) ?? "");
            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }

    [Fact]
    public void RotationMatrix()
    {
        var errors = new List<string>();
        int n = 0;
        foreach (var (name, a) in Cases("rotmat"))
        {
            double[] angs = a["angles"].Doubles, cs = a["centres"].Doubles, m = a["M"].Doubles;
            int nc = cs.Length / 2;
            for (int i = 0; i < angs.Length; i++)
            {
                for (int j = 0; j < nc; j++)
                {
                    double[] got = Cv.GetRotationMatrix2D(cs[j * 2], cs[(j * 2) + 1], angs[i], 1.0);
                    for (int k = 0; k < 6; k++)
                        if (got[k] != m[(((i * nc) + j) * 6) + k]) { errors.Add($"angle {angs[i]:R} centre {j}: M[{k}] {got[k]:R} vs {m[(((i * nc) + j) * 6) + k]:R}"); break; }
                }
            }

            n++;
        }

        Report(errors, n);
    }

    [Fact]
    public void ColorConversion()
    {
        var errors = new List<string>();
        int n = 0;
        foreach (var (name, a) in Cases("bgr2gray_f32_"))
        {
            NpyArray src = a["src"];
            float[] got = ImageReader.BgrToGrayFloat(src.Floats, src.Shape[1], src.Shape[0]);
            errors.Add(DiffFloats(name, a["dst"], new FloatImage(src.Shape[1], src.Shape[0], got)) ?? "");
            n++;
        }

        foreach (var (name, a) in Cases("rgb2gray_u8"))
        {
            NpyArray src = a["src"];
            errors.Add(DiffBytes(name + " rgb", a["rgb"], Cv.CvtColorToGray(src.Bytes, src.Shape[1], src.Shape[0], 3, bgr: false)) ?? "");
            errors.Add(DiffBytes(name + " bgr", a["bgr"], Cv.CvtColorToGray(src.Bytes, src.Shape[1], src.Shape[0], 3, bgr: true)) ?? "");
            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }

    [Fact]
    public void ReadImage()
    {
        var errors = new List<string>();
        int n = 0;
        string docs = TestData.Documents ?? throw Xunit.Sdk.SkipException.ForSkip("no documents");
        string dir = TestData.RequireFixture("imaging");
        foreach (var (name, a) in Cases("read_"))
        {
            string stem = name[5..];
            string path = Directory.GetFiles(docs, stem + ".*").Single();
            List<GrayImage> frames = ImageReader.TiffFrames(path) ?? [ImageReader.ReadImage(path)];
            if (frames.Count != (int)a["n"].Scalar) errors.Add($"{name}: {frames.Count} frames vs {a["n"].Scalar}");
            for (int k = 0; k < Math.Min(frames.Count, (int)a["n"].Scalar); k++)
                errors.Add(DiffBytes($"{name} page {k}", a[$"page{k}"], frames[k]) ?? "");
            double dpi = ImageReader.ImageDpi(path);
            if (dpi != a["dpi"].Scalar) errors.Add($"{name}: dpi {dpi} vs {a["dpi"].Scalar}");
            n++;
        }

        foreach (var (name, a) in Cases("png_"))
        {
            string path = Path.Combine(dir, name[4..] + ".png");
            errors.Add(DiffBytes(name, a["read"], ImageReader.ReadImage(path)) ?? "");
            if (ImageReader.PngHasAlpha(path) != a["has_alpha"].Bool) errors.Add($"{name}: has_alpha");
            if ((ImageReader.OverWhite(path) is null) != a["over_white_none"].Bool) errors.Add($"{name}: over_white null-ness");
            if (ImageReader.ImageDpi(path) != a["dpi"].Scalar) errors.Add($"{name}: dpi {ImageReader.ImageDpi(path)} vs {a["dpi"].Scalar}");
            n++;
        }

        // synthetic JPEGs (dump_imaging.py): sampling factors, progressive, restart intervals, gray, odd sizes, EXIF orientation
        foreach (var (name, a) in Cases("jpeg_"))
        {
            errors.Add(DiffBytes(name, a["read"], ImageReader.ReadImage(Path.Combine(dir, name + ".jpg"))) ?? "");
            n++;
        }

        Report([.. errors.Where(e => e.Length > 0)], n);
    }
}
