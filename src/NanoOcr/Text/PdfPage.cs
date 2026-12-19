using System.Text;
using NanoOcr.Core;
using NanoOcr.Pipeline;
using NanoOcr.Imaging;
using NanoOcr.Pdf;
using P = NanoOcr.Pdf.Pdfium;

namespace NanoOcr;

/// <summary>A check box found on a PDF page (Python: <c>[x0, y0, x1, y1, state]</c>; state true / false / null).</summary>
public sealed record Checkbox(double X0, double Y0, double X1, double Y1, bool? State);

/// <summary>
/// Port of the dataclass <c>pdfpage.PdfPage</c>: a rendered PDF page and its text layer in the same pixel frame
/// (named apart from the module class <see cref="PdfPage"/> and from <see cref="Pdf.PdfPage"/>, the pdfium page handle).
/// </summary>
public sealed class RenderedPage
{
    /// <summary>[H, W] uint8, 255 = paper.</summary>
    public required GrayImage Gray { get; init; }
    /// <summary>Pixels per PDF point.</summary>
    public required double Scale { get; init; }
    public required Chars Chars { get; init; }
    /// <summary>The page's /Rotate in degrees.</summary>
    public required int Rotation { get; init; }
    /// <summary>Share of the page covered by image objects.</summary>
    public double ImageArea { get; init; }
    /// <summary>Union box of the image objects (page pixels), null without images.</summary>
    public double[]? ImageBox { get; init; }
    /// <summary>Each image object's box (page pixels).</summary>
    public List<double[]> ImageBoxes { get; init; } = [];
    public Dictionary<string, object> Meta { get; init; } = [];
    /// <summary>[N][4] horizontal rules, pixels.</summary>
    public float[][] Rules { get; init; } = [];
    public int[] RuleFill { get; init; } = [];
    /// <summary>[N][4] vertical rules, pixels.</summary>
    public float[][] VRules { get; init; } = [];
    public int[] VRuleFill { get; init; } = [];
    /// <summary>Quarter turns counter-clockwise applied by <see cref="PdfPage.Turn"/>.</summary>
    public int Turned { get; init; }
    public List<Checkbox> Checkboxes { get; init; } = [];
    /// <summary>
    /// Python's <c>PAGE_SIZES[(id(pdf), index)]</c>: the page size in points as displayed (rotation applied), recorded
    /// by <see cref="PdfPage.LoadPage"/> (0 x 0 for a page made by <see cref="PdfPage.Turn"/>, which Python does not record).
    /// </summary>
    public (double Width, double Height) PageSize { get; init; }
}

// Port of pdfpage.py (the part used by other areas is in PdfPage.Shared.cs). PDF pages: render to grayscale and read the
// text layer's characters, both in the same pixel frame (see the module docstring).
public static partial class PdfPage
{
    private static readonly Dictionary<int, string> Rad = new()
    {
        [0x2EA0] = "\u6c11", [0x2EC4] = "\u897f", [0x2EC5] = "\u89c1", [0x2EC8] = "\u8ba0", [0x2EC9] = "\u8d1d",
        [0x2ECB] = "\u8f66", [0x2ED3] = "\u957f", [0x2ED4] = "\u95e8", [0x2ED8] = "\u9752", [0x2EDA] = "\u9875",
        [0x2EDB] = "\u98ce", [0x2EDC] = "\u98de", [0x2EDD] = "\u98df", [0x2EE0] = "\u9963", [0x2EE2] = "\u9a6c",
        [0x2EE4] = "\u9b3c", [0x2EE5] = "\u9c7c", [0x2EE6] = "\u9e1f", [0x2EE8] = "\u9ea6", [0x2EE9] = "\u9ec4",
        [0x2EEC] = "\u9f50", [0x2EEE] = "\u9f7f", [0x2EF0] = "\u9f99",
    };

    /// <summary><c>pdfpage._rad</c>: a radical code point read as the ideograph it prints.</summary>
    internal static string RadToHan(string c)
    {
        int o = char.ConvertToUtf32(c, 0);
        if (Rad.TryGetValue(o, out string? h)) return h;
        string n = PyNormalize.Nfkc(c);
        return Py.CodePoints(n).Length == 1 ? n : c;
    }

    /// <summary><c>pdfpage.INVISIBLE_MODE</c>: PDF text render mode 3.</summary>
    public const int InvisibleMode = 3;
    /// <summary><c>pdfpage.RULE_MAX_PT</c>.</summary>
    public const double RuleMaxPt = 2.0;
    /// <summary><c>pdfpage.MIN_CONTRAST</c>.</summary>
    public const int MinContrast = 30;
    /// <summary><c>pdfpage.MAX_PIXELS</c>.</summary>
    public const double MaxPixels = 40e6;
    // NESTED_IMAGES, BLANK_TRUST, CHECKBOXES, SHRIKE_RAW, SHRIKE_WALK, CHARS_NP: defaults (all on); CHARS_NP and the native
    // libraries change no value, so the per-character path is ported.

    /// <summary>
    /// <c>pdfpage._affine</c>: the [2, 3] matrix taking PDF page points to pixels of a width x height render (rotate 0),
    /// fitted from pdfium's own mapping of three points.
    /// </summary>
    internal static double[] Affine(IntPtr page, int width, int height)
    {
        Span<(double X, double Y)> src = [(0.0, 0.0), (1000.0, 0.0), (0.0, 1000.0)];
        Span<int> dx = stackalloc int[3], dy = stackalloc int[3];
        for (int k = 0; k < 3; k++)
        {
            if (!P.FPDF_PageToDevice(page, 0, 0, width, height, 0, src[k].X, src[k].Y, out dx[k], out dy[k]))
                throw new InvalidOperationException("FPDF_PageToDevice failed");
        }

        return [(dx[1] - dx[0]) / 1000.0, (dx[2] - dx[0]) / 1000.0, dx[0], (dy[1] - dy[0]) / 1000.0, (dy[2] - dy[0]) / 1000.0, dy[0]];
    }

    /// <summary><c>pdfpage._quarter</c>: a direction on the rendered page as quarter turns clockwise from
    /// left-to-right, or -1 when not within 10 degrees of one.</summary>
    internal static int Quarter(double dx, double dy)
    {
        double ang = PyMathFn.Mod(PyMathFn.Degrees(Math.Atan2(dy, dx)), 360.0);
        int q = PyMathFn.IntMod((int)Py.Round(ang / 90.0), 4);
        double off = Math.Abs(PyMathFn.Mod((ang - 90.0 * q) + 180.0, 360.0) - 180.0);
        return off <= 10.0 ? q : -1;
    }

    private readonly record struct PageObject(IntPtr Obj, int Kind, double[] Px, double[] Py);

    // pdfpage._objects: (object, type, px, py) for each top-level page object of a kind (text, path, image) that has
    // bounds; px / py the pixel coordinates of the bounding box's corners (l,b) (r,b) (l,t) (r,t)
    private static List<PageObject> Objects(IntPtr page, double[] a)
    {
        var objs = new List<PageObject>();
        int n = P.FPDFPage_CountObjects(page);
        for (int i = 0; i < n; i++)
        {
            IntPtr obj = P.FPDFPage_GetObject(page, i);
            int kind = P.FPDFPageObj_GetType(obj);
            if (kind is not (P.FPDF_PAGEOBJ_TEXT or P.FPDF_PAGEOBJ_PATH or P.FPDF_PAGEOBJ_IMAGE)) continue;
            if (P.FPDFPageObj_GetBounds(obj, out float l, out float b, out float r, out float t) == 0) continue;
            (double[] px, double[] py) = Corners(a, l, b, r, t);
            objs.Add(new PageObject(obj, kind, px, py));
        }

        return objs;
    }

    private static (double[] Px, double[] Py) Corners(double[] a, double l, double b, double r, double t)
    {
        double[] xs = [l, r, l, r], ys = [b, b, t, t];
        var px = new double[4];
        var py = new double[4];
        for (int k = 0; k < 4; k++)
        {
            px[k] = a[0] * xs[k] + a[1] * ys[k] + a[2];
            py[k] = a[3] * xs[k] + a[4] * ys[k] + a[5];
        }

        return (px, py);
    }

    private static double Min(double[] v) => Math.Min(Math.Min(v[0], v[1]), Math.Min(v[2], v[3]));
    private static double Max(double[] v) => Math.Max(Math.Max(v[0], v[1]), Math.Max(v[2], v[3]));
    private static double Min(List<double> v) => v.Min();
    private static double Max(List<double> v) => v.Max();

    /// <summary><c>pdfpage._invisible_rects</c>: boxes (pixels) of the text objects drawn in the invisible mode.</summary>
    private static List<float[]> InvisibleRects(List<PageObject> objs)
    {
        var out_ = new List<float[]>();
        foreach (PageObject o in objs)
        {
            if (o.Kind != P.FPDF_PAGEOBJ_TEXT || P.FPDFTextObj_GetTextRenderMode(o.Obj) != InvisibleMode) continue;
            out_.Add([(float)Min(o.Px), (float)Min(o.Py), (float)Max(o.Px), (float)Max(o.Py)]);
        }

        return out_;
    }

    // np.array([[m.a, m.c, m.e], [m.b, m.d, m.f], [0, 0, 1]])
    private static double[,] Mat(FsMatrix m) => new double[,] { { m.A, m.C, m.E }, { m.B, m.D, m.F }, { 0, 0, 1 } };

    private static double[,] MatMul(double[,] x, double[,] y)
    {
        var r = new double[3, 3];
        for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            r[i, j] = x[i, 0] * y[0, j] + x[i, 1] * y[1, j] + x[i, 2] * y[2, j];
        return r;
    }

    /// <summary><c>pdfpage._nested_images</c>: image objects inside Form XObjects (corners in pixels).</summary>
    private static List<(double[] Px, double[] Py)> NestedImages(IntPtr page, double[] a)
    {
        var out_ = new List<(double[], double[])>();

        void Walk(IntPtr obj, double[,] m, int depth)
        {
            int n = P.FPDFFormObj_CountObjects(obj);
            for (int k = 0; k < n; k++)
            {
                IntPtr ch = P.FPDFFormObj_GetObject(obj, (uint)k);
                int kind = P.FPDFPageObj_GetType(ch);
                if (kind == P.FPDF_PAGEOBJ_FORM && depth < 6)
                {
                    if (P.FPDFPageObj_GetMatrix(ch, out FsMatrix fm) != 0) Walk(ch, MatMul(m, Mat(fm)), depth + 1);
                    continue;
                }

                if (kind != P.FPDF_PAGEOBJ_IMAGE) continue;
                if (P.FPDFPageObj_GetBounds(ch, out float l, out float b, out float r, out float t) == 0) continue;
                double[] xs = [l, r, l, r], ys = [b, b, t, t];
                var px = new double[4];
                var py = new double[4];
                for (int i = 0; i < 4; i++)
                {
                    double X = m[0, 0] * xs[i] + m[0, 1] * ys[i] + m[0, 2];
                    double Y = m[1, 0] * xs[i] + m[1, 1] * ys[i] + m[1, 2];
                    px[i] = a[0] * X + a[1] * Y + a[2];
                    py[i] = a[3] * X + a[4] * Y + a[5];
                }

                out_.Add((px, py));
            }
        }

        int count = P.FPDFPage_CountObjects(page);
        for (int i = 0; i < count; i++)
        {
            IntPtr obj = P.FPDFPage_GetObject(page, i);
            if (P.FPDFPageObj_GetType(obj) != P.FPDF_PAGEOBJ_FORM) continue;
            if (P.FPDFPageObj_GetMatrix(obj, out FsMatrix m) != 0) Walk(obj, Mat(m), 1);
        }

        return out_;
    }

    private static unsafe string AnnotStr(IntPtr a, string key)
    {
        nuint n = P.FPDFAnnot_GetStringValue(a, key, null, 0);
        if (n <= 2) return "";
        var buf = new ushort[(int)n / 2 + 1];
        fixed (ushort* p = buf) P.FPDFAnnot_GetStringValue(a, key, p, n);
        byte[] bytes = new byte[buf.Length * 2];
        Buffer.BlockCopy(buf, 0, bytes, 0, bytes.Length);
        return Encoding.Unicode.GetString(bytes, 0, (int)n - 2);
    }

    /// <summary><c>pdfpage._diagonal</c>: a path with at least one clearly diagonal segment.</summary>
    private static bool Diagonal(IntPtr obj)
    {
        int n = P.FPDFPath_CountSegments(obj);
        if (n < 2 || n > 64) return false;
        var pts = new List<(int T, double X, double Y)>();
        for (int k = 0; k < n; k++)
        {
            IntPtr seg = P.FPDFPath_GetPathSegment(obj, k);
            if (seg == IntPtr.Zero || P.FPDFPathSegment_GetPoint(seg, out float x, out float y) == 0) return false;
            pts.Add((P.FPDFPathSegment_GetType(seg), x, y));
        }

        for (int k = 0; k + 1 < pts.Count; k++)
        {
            (_, double xa, double ya) = pts[k];
            (int t1, double xb, double yb) = pts[k + 1];
            if (t1 != P.FPDF_SEGMENT_LINETO) continue;
            double dx = Math.Abs(xb - xa), dy = Math.Abs(yb - ya);
            double m = PyMax(PyMax(dx, dy), 1e-6);
            if (dx > 0.25 * m * 2 && dy > 0.25 * m * 2 && PyMax(dx, dy) > 1.0) return true;
        }

        return false;
    }

    // Python's max(a, b): a unless b > a
    private static double PyMax(double a, double b) => b > a ? b : a;
    private static double PyMin(double a, double b) => b < a ? b : a;

    /// <summary><c>pdfpage._checkboxes</c>: check boxes in page pixels (widgets, then stroked squares).</summary>
    private static List<Checkbox> Checkboxes(IntPtr page, double[] a, double scale, List<PageObject> objs)
    {
        var out_ = new List<Checkbox>();
        int na = P.FPDFPage_GetAnnotCount(page);
        for (int k = 0; k < na; k++)
        {
            IntPtr an = P.FPDFPage_GetAnnot(page, k);
            try
            {
                if (P.FPDFAnnot_GetSubtype(an) != P.FPDF_ANNOT_WIDGET || P.FPDFAnnot_HasKey(an, "AS") == 0) continue;
                if (P.FPDFAnnot_GetRect(an, out FsRectF r) == 0) continue;
                double w = Math.Abs((double)r.Right - r.Left), h = Math.Abs((double)r.Top - r.Bottom);
                if (!(3 <= w && w <= 24 && 3 <= h && h <= 24 && 0.5 <= w / PyMax(h, 0.1) && w / PyMax(h, 0.1) <= 2.0)) continue;
                (double[] px, double[] py) = Corners(a, r.Left, r.Bottom, r.Right, r.Top);
                string s = AnnotStr(an, "AS");
                out_.Add(new Checkbox(Min(px), Min(py), Max(px), Max(py), s is not ("" or "Off")));
            }
            finally
            {
                if (an != IntPtr.Zero) P.FPDFPage_CloseAnnot(an);
            }
        }

        int widgets = out_.Count;
        var paths = new List<(IntPtr Obj, double X0, double Y0, double X1, double Y1)>();
        foreach (PageObject o in objs)
            if (o.Kind == P.FPDF_PAGEOBJ_PATH) paths.Add((o.Obj, Min(o.Px), Min(o.Py), Max(o.Px), Max(o.Py)));
        double lo = 4.5 * scale, hi = 18.0 * scale;
        foreach ((IntPtr obj, double x0, double y0, double x1, double y1) in paths)
        {
            double w = x1 - x0, h = y1 - y0;
            if (!(lo <= w && w <= hi && lo <= h && h <= hi && 0.75 <= w / PyMax(h, 0.1) && w / PyMax(h, 0.1) <= 1.33)) continue;
            int fm = 0, st = 0;
            if (P.FPDFPath_GetDrawMode(obj, ref fm, ref st) == 0 || st == 0) continue;
            bool Covered(int from, int to)
            {
                for (int i = from; i < to; i++)
                {
                    Checkbox b = out_[i];
                    if (PyMin(x1, b.X1) - PyMax(x0, b.X0) > 0.5 * w && PyMin(y1, b.Y1) - PyMax(y0, b.Y0) > 0.5 * h) return true;
                }

                return false;
            }

            if (Covered(0, widgets)) continue;
            bool inner = false;
            foreach ((IntPtr o, double q0, double r0, double q2, double r2) in paths)
            {
                if (o != obj && q0 > x0 + 0.5 && q2 < x1 - 0.5 && r0 > y0 + 0.5 && r2 < y1 - 0.5
                    && (q2 - q0) > 0.3 * w && (r2 - r0) > 0.3 * h && Diagonal(o))
                {
                    inner = true;
                    break;
                }
            }

            if (Covered(widgets, out_.Count)) continue;
            out_.Add(new Checkbox(x0, y0, x1, y1, inner ? true : null));
        }

        return out_;
    }

    /// <summary><c>pdfpage._scan_like</c>: a nested image that reads as a scan.</summary>
    private static bool ScanLike(List<double> px, List<double> py, int w, int h, Chars? chars)
    {
        double x0 = Math.Clamp(Min(px), 0, w), x1 = Math.Clamp(Max(px), 0, w);
        double y0 = Math.Clamp(Min(py), 0, h), y1 = Math.Clamp(Max(py), 0, h);
        double area = (x1 - x0) * (y1 - y0);
        if (area < 0.10 * w * h) return false;
        if (chars is null || chars.Count == 0) return true;
        float fx0 = (float)x0, fx1 = (float)x1, fy0 = (float)y0, fy1 = (float)y1;
        var prod = new List<float>();
        for (int i = 0; i < chars.Count; i++)
        {
            float[] t = chars.Tight[i];
            float ix = MathF.Max(NpMin(t[2], fx1) - NpMax(t[0], fx0), 0f);
            float iy = MathF.Max(NpMin(t[3], fy1) - NpMax(t[1], fy0), 0f);
            if (!chars.Invisible[i]) prod.Add(ix * iy);
        }

        return Py.PairwiseSum(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(prod)) <= 0.03 * area;
    }

    // np.minimum / np.maximum (NaN propagates)
    private static float NpMin(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Min(a, b);
    private static float NpMax(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Max(a, b);

    /// <summary><c>pdfpage._images</c>: the share of the page image objects cover (a 64 x 64 grid), their union box and
    /// each one's box.</summary>
    private static (double Area, double[]? Box) Images(IntPtr page, double[] a, int w, int h, List<double[]>? boxes,
        Chars? chars, List<PageObject> all)
    {
        var grid = new bool[64 * 64];
        double[]? box = null;
        var objs = new List<(double[] Px, double[] Py)>();
        foreach (PageObject o in all)
            if (o.Kind == P.FPDF_PAGEOBJ_IMAGE) objs.Add((o.Px, o.Py));
        List<(double[] Px, double[] Py)> nest = NestedImages(page, a);
        if (nest.Count > 0)
        {
            var PX = new List<double>();
            var PY = new List<double>();
            foreach ((double[] px, double[] py) in nest)
            {
                PX.AddRange(px);
                PY.AddRange(py);
            }

            if (ScanLike(PX, PY, w, h, chars)) objs.AddRange(nest);
        }

        foreach ((double[] px, double[] py) in objs)
        {
            double mnx = Min(px), mxx = Max(px), mny = Min(py), mxy = Max(py);
            int x0 = (int)(Math.Clamp(mnx, 0, w) / Math.Max(w, 1) * 64), x1 = (int)(Math.Clamp(mxx, 0, w) / Math.Max(w, 1) * 64);
            int y0 = (int)(Math.Clamp(mny, 0, h) / Math.Max(h, 1) * 64), y1 = (int)(Math.Clamp(mxy, 0, h) / Math.Max(h, 1) * 64);
            for (int y = y0; y < Math.Min(Math.Max(y1, y0 + 1), 64); y++)
            for (int x = x0; x < Math.Min(Math.Max(x1, x0 + 1), 64); x++)
                grid[y * 64 + x] = true;
            double[] bb = [Math.Clamp(mnx, 0, w), Math.Clamp(mny, 0, h), Math.Clamp(mxx, 0, w), Math.Clamp(mxy, 0, h)];
            box = box is null ? bb : [PyMin(box[0], bb[0]), PyMin(box[1], bb[1]), PyMax(box[2], bb[2]), PyMax(box[3], bb[3])];
            boxes?.Add(bb);
        }

        int set = 0;
        foreach (bool g in grid) if (g) set++;
        return (set / 4096.0, box);
    }

    /// <summary><c>pdfpage._rules</c>: thin path (or tiny image) objects as pixel boxes with their fill colours.</summary>
    private static (float[][] H, int[] HF, float[][] V, int[] VF) Rules(double[] a, List<PageObject> objs)
    {
        var hb = new List<float[]>();
        var hf = new List<int>();
        var vb = new List<float[]>();
        var vf = new List<int>();
        double sc = PyMathFn.Hypot(a[0], a[3]);
        foreach (PageObject o in objs)
        {
            if (o.Kind is not (P.FPDF_PAGEOBJ_PATH or P.FPDF_PAGEOBJ_IMAGE)) continue;
            double w = (Max(o.Px) - Min(o.Px)) / sc, h = (Max(o.Py) - Min(o.Py)) / sc;
            List<float[]> boxes;
            List<int> fills;
            if (0 <= h && h <= RuleMaxPt && w >= 2 * PyMax(h, 0.05))
            {
                boxes = hb;
                fills = hf;
            }
            else if (0 <= w && w <= RuleMaxPt && h >= 2 * PyMax(w, 0.05))
            {
                boxes = vb;
                fills = vf;
            }
            else
            {
                continue;
            }

            boxes.Add([(float)Min(o.Px), (float)Min(o.Py), (float)Max(o.Px), (float)Max(o.Py)]);
            if (o.Kind == P.FPDF_PAGEOBJ_IMAGE) fills.Add(-1);
            else if (P.FPDFPageObj_GetFillColor(o.Obj, out uint r, out uint g, out uint b, out _) != 0) fills.Add((int)((r << 16) | (g << 8) | b));
            else if (P.FPDFPageObj_GetStrokeColor(o.Obj, out r, out g, out b, out _) != 0) fills.Add((int)((r << 16) | (g << 8) | b));
            else fills.Add(-1);
        }

        return (hb.ToArray(), hf.ToArray(), vb.ToArray(), vf.ToArray());
    }

    /// <summary><c>pdfpage.turn_points</c> on one point of a W x H page after k quarter turns counter-clockwise.</summary>
    public static (double X, double Y) TurnPoint(double x, double y, int k, double W, double H) => PyMathFn.IntMod(k, 4) switch
    {
        0 => (x, y),
        1 => (y, W - x),
        2 => (W - x, H - y),
        _ => (H - y, x),
    };

    /// <summary><c>pdfpage.turn_points</c> on float32 coordinates (numpy: float32 array against an int size).</summary>
    public static (float X, float Y) TurnPoint(float x, float y, int k, int W, int H) => PyMathFn.IntMod(k, 4) switch
    {
        0 => (x, y),
        1 => (y, W - x),
        2 => (W - x, H - y),
        _ => (H - y, x),
    };

    /// <summary><c>pdfpage.turn_boxes</c>: [N][4] boxes of a W x H page after k quarter turns counter-clockwise (new
    /// arrays, float32).</summary>
    public static float[][] TurnBoxes(IReadOnlyList<float[]> b, int k, int W, int H)
    {
        var out_ = new float[b.Count][];
        for (int i = 0; i < b.Count; i++) out_[i] = TurnBox(b[i], k, W, H);
        return out_;
    }

    /// <summary><c>pdfpage.turn_boxes</c> on one box.</summary>
    public static float[] TurnBox(float[] b, int k, int W, int H)
    {
        if (PyMathFn.IntMod(k, 4) == 0) return (float[])b.Clone();
        (float xa, float ya) = TurnPoint(b[0], b[1], k, W, H);
        (float xb, float yb) = TurnPoint(b[2], b[3], k, W, H);
        return [NpMin(xa, xb), NpMin(ya, yb), NpMax(xa, xb), NpMax(ya, yb)];
    }

    /// <summary>
    /// <c>pdfpage.turn</c>: the page turned k quarter turns counter-clockwise (np.rot90's sense): text whose direction was
    /// quarter k now runs left to right. Image, character boxes, origins, directions, rules and the image box move
    /// together; the character lists and the other per-character arrays are shared with <paramref name="pg"/>, and
    /// (as in Python) check boxes and image boxes are not carried over.
    /// </summary>
    public static RenderedPage Turn(RenderedPage pg, int k)
    {
        k = PyMathFn.IntMod(k, 4);
        if (k == 0) return pg;
        int H = pg.Gray.Height, W = pg.Gray.Width;
        Chars ch = pg.Chars;
        var origin = new float[ch.Count][];
        var q = new sbyte[ch.Count];
        for (int i = 0; i < ch.Count; i++)
        {
            (float ox, float oy) = TurnPoint(ch.Origin[i][0], ch.Origin[i][1], k, W, H);
            origin[i] = [ox, oy];
            q[i] = ch.Quarter[i] >= 0 ? (sbyte)PyMathFn.IntMod(ch.Quarter[i] - k, 4) : (sbyte)-1;
        }

        var chars = new Chars
        {
            Text = ch.Text, Loose = TurnBoxes(ch.Loose, k, W, H), Tight = TurnBoxes(ch.Tight, k, W, H), Size = ch.Size,
            Quarter = q, Generated = ch.Generated, Weight = ch.Weight, Invisible = ch.Invisible, Unmapped = ch.Unmapped,
            UnmappedMath = ch.UnmappedMath, Font = ch.Font, Flags = ch.Flags, Origin = origin, Fill = ch.Fill,
        };
        float[][] hr = TurnBoxes(pg.Rules, k, W, H), vr = TurnBoxes(pg.VRules, k, W, H);
        int[] hf = pg.RuleFill, vf = pg.VRuleFill;
        if (k % 2 == 1)
        {
            (hr, vr) = (vr, hr);
            (hf, vf) = (vf, hf);
        }

        double[]? ib = null;
        if (pg.ImageBox is { } box)
        {
            (double xa, double ya) = TurnPoint(box[0], box[1], k, W, H);
            (double xb, double yb) = TurnPoint(box[2], box[3], k, W, H);
            ib = [PyMin(xa, xb), PyMin(ya, yb), PyMax(xa, xb), PyMax(ya, yb)];
        }

        return new RenderedPage
        {
            Gray = Rot90(pg.Gray, k), Scale = pg.Scale, Chars = chars, Rotation = pg.Rotation, ImageArea = pg.ImageArea,
            ImageBox = ib, Meta = pg.Meta, Rules = hr, RuleFill = hf, VRules = vr, VRuleFill = vf,
            Turned = (pg.Turned + k) % 4,
        };
    }

    /// <summary><c>np.ascontiguousarray(np.rot90(gray, k))</c>: k quarter turns counter-clockwise.</summary>
    public static GrayImage Rot90(GrayImage g, int k)
    {
        k = PyMathFn.IntMod(k, 4);
        int H = g.Height, W = g.Width;
        byte[] s = g.Pixels;
        if (k == 0) return new GrayImage(W, H, (byte[])s.Clone());
        if (k == 2)
        {
            var d = new byte[W * H];
            for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++)
                d[i * W + j] = s[(H - 1 - i) * W + (W - 1 - j)];
            return new GrayImage(W, H, d);
        }

        var r = new byte[W * H];   // result is W rows x H columns
        if (k == 1)
        {
            // out[i, j] = in[j, W - 1 - i]
            for (int i = 0; i < W; i++)
            for (int j = 0; j < H; j++)
                r[i * H + j] = s[j * W + (W - 1 - i)];
        }
        else
        {
            // out[i, j] = in[H - 1 - j, i]
            for (int i = 0; i < W; i++)
            for (int j = 0; j < H; j++)
                r[i * H + j] = s[(H - 1 - j) * W + i];
        }

        return new GrayImage(H, W, r);
    }

    /// <summary><c>pdfpage._font_name</c>: the base name without a subset prefix ("ABCDEF+").</summary>
    internal static string FontName(ReadOnlySpan<byte> raw)
    {
        string s = Encoding.Latin1.GetString(raw);
        if (s.Length > 7 && s[6] == '+' && PyUnicode.IsUpper(s[..6]) && PyUnicode.IsAlpha(s[..6])) s = s[7..];
        return s;
    }

    /// <summary>
    /// <c>pdfpage.read_chars</c> (the per-character path <c>_Answers._pdfium</c> + the loop + <c>_finish_chars</c>): the
    /// text page's characters in the pixel frame of <paramref name="a"/>. <paramref name="keepShrikeRaw"/>: keep pdfium's raw
    /// answers for the marks pass when not null (<c>_shrike_raw</c>).
    /// </summary>
    internal static unsafe Chars ReadChars(IntPtr page, double[] a, bool keepShrikeRaw = false, double pageW = 0, double pageH = 0)
    {
        IntPtr tp = P.FPDFText_LoadPage(page);
        int n = P.FPDFText_CountChars(tp);
        var uni = new uint[n];
        var maperr = new int[n];
        var tok = new bool[n];
        var tb = new double[n][];
        var lok = new bool[n];
        var lb = new double[n][];
        var fs = new double[n];
        var mok = new bool[n];
        var mt = new double[n][];
        var ang = new double[n];
        var ook = new bool[n];
        var org = new double[n][];
        var gen = new int[n];
        var wt = new int[n];
        var font = new string?[n];
        var ffl = new int[n];
        var fillok = new bool[n];
        var fill = new int[n];
        ShrikeRaw? raw = null;
        var fontCache = new Dictionary<string, string>();
        try
        {
            byte* fbuf = stackalloc byte[256];   // one buffer for all, as Python's ctypes buffer
            new Span<byte>(fbuf, 256).Clear();
            for (int i = 0; i < n; i++)
            {
                uni[i] = P.FPDFText_GetUnicode(tp, i);
                maperr[i] = P.FPDFText_HasUnicodeMapError(tp, i);
                double l = 0, r = 0, b = 0, t = 0;
                tok[i] = P.FPDFText_GetCharBox(tp, i, ref l, ref r, ref b, ref t) != 0;
                tb[i] = [l, r, b, t];
                FsRectF rect = default;
                lok[i] = P.FPDFText_GetLooseCharBox(tp, i, ref rect) != 0;
                lb[i] = [rect.Left, rect.Bottom, rect.Right, rect.Top];
                fs[i] = P.FPDFText_GetFontSize(tp, i);
                mok[i] = P.FPDFText_GetMatrix(tp, i, out FsMatrix m) != 0;
                mt[i] = [m.A, m.B, m.C, m.D];
                ang[i] = mok[i] ? 0.0 : P.FPDFText_GetCharAngle(tp, i);
                ook[i] = P.FPDFText_GetCharOrigin(tp, i, out double ox, out double oy) != 0;
                org[i] = [ox, oy];
                gen[i] = P.FPDFText_IsGenerated(tp, i);
                wt[i] = P.FPDFText_GetFontWeight(tp, i);
                int fflag = 0;
                if (P.FPDFText_GetFontInfo(tp, i, fbuf, 256, &fflag) != 0)
                {
                    var span = new ReadOnlySpan<byte>(fbuf, 256);
                    int z = span.IndexOf((byte)0);
                    font[i] = Encoding.Latin1.GetString(z < 0 ? span : span[..z]);
                }

                ffl[i] = fflag;
                fillok[i] = P.FPDFText_GetFillColor(tp, i, out uint cr, out uint cg, out uint cb, out _) != 0;
                fill[i] = (int)((cr << 16) | (cg << 8) | cb);
            }

            if (keepShrikeRaw)
                raw = ShrikeExtract.RawFromPage(page, tp, pageW, pageH, uni, tok, tb, lok, lb, gen, fillok, fill);
        }
        finally
        {
            P.FPDFText_ClosePage(tp);
        }

        var texts = new List<string>(n);
        var loose = new List<double[]>(n);
        var tight = new List<double[]>(n);
        var quarter = new List<sbyte>(n);
        var gens = new List<bool>(n);
        var weight = new List<short>(n);
        var sizes = new List<double>(n);
        var origins = new List<double[]?>(n);
        var fonts = new List<string>(n);
        var flags = new List<int>(n);
        var fills = new List<int>(n);
        int unmapped = 0;
        var umIdx = new List<int>();
        bool skip = false;
        for (int i = 0; i < n; i++)
        {
            if (skip)
            {
                skip = false;
                continue;
            }

            long u = uni[i];
            if (u is >= 0xD800 and <= 0xDBFF && i + 1 < n)
            {
                long u2 = uni[i + 1];
                if (u2 is >= 0xDC00 and <= 0xDFFF)
                {
                    u = 0x10000 + ((u - 0xD800) << 10) + (u2 - 0xDC00);
                    skip = true;
                }
            }

            string c = u is >= 0 and <= 0x10FFFF && u is not (>= 0xD800 and <= 0xDFFF) ? char.ConvertFromUtf32((int)u) : "\ufffd";
            if (c == "\x02") c = "\u00ad";
            if (maperr[i] == 1)
            {
                unmapped++;
                umIdx.Add(texts.Count);
            }

            double[]? tbox = tok[i] ? [tb[i][0], tb[i][2], tb[i][1], tb[i][3]] : null;
            double[]? lbox = lok[i] ? (double[])lb[i].Clone() : tbox;
            if (tbox is null && lbox is null) tbox = lbox = [0.0, 0.0, 0.0, 0.0];
            tbox ??= lbox;
            lbox ??= tbox;
            double vx, vy, ux, uy;
            if (mok[i])
            {
                (vx, vy, ux, uy) = (mt[i][0], mt[i][1], mt[i][2], mt[i][3]);
            }
            else
            {
                double an = ang[i];
                (vx, vy) = an >= 0 ? (Math.Cos(an), Math.Sin(an)) : (1.0, 0.0);
                (ux, uy) = (-vy, vx);
            }

            double px = a[0] * vx + a[1] * vy;
            double py = a[3] * vx + a[4] * vy;
            double upx = a[0] * ux + a[1] * uy;
            double upy = a[3] * ux + a[4] * uy;
            double[]? o = ook[i] ? [a[0] * org[i][0] + a[1] * org[i][1] + a[2], a[3] * org[i][0] + a[4] * org[i][1] + a[5]] : null;
            int c0 = char.ConvertToUtf32(c, 0);
            if (c0 is >= 0x2E80 and <= 0x2FDF) c = RadToHan(c);
            texts.Add(c);
            tight.Add(tbox!);
            loose.Add(lbox!);
            quarter.Add((sbyte)Quarter(px, py));
            sizes.Add(fs[i] > 0 ? fs[i] * PyMathFn.Hypot(upx, upy) : 0.0);
            origins.Add(o);
            gens.Add(gen[i] == 1);
            weight.Add((short)wt[i]);
            fonts.Add(font[i] is { } f ? FontNameCached(f) : "");
            flags.Add(ffl[i]);
            fills.Add(fillok[i] ? fill[i] : -1);

            string FontNameCached(string f)
            {
                if (!fontCache.TryGetValue(f, out string? name)) fontCache[f] = name = FontName(Encoding.Latin1.GetBytes(f));
                return name;
            }
        }

        Chars chars = FinishChars(a, texts, loose, tight, quarter, gens, weight, sizes, origins, fonts, flags, fills, unmapped);
        int um = 0;
        foreach (int k in umIdx)
            if (k < fonts.Count && MathFont.IsMatch(fonts[k])) um++;
        chars.UnmappedMath = um;
        chars.ShrikeRaw = raw;
        return chars;
    }

    /// <summary><c>pdfpage._finish_chars</c>: boxes to pixels, sizes where pdfium has none, the font box rebuilt from the
    /// baseline origin.</summary>
    private static Chars FinishChars(double[] a, List<string> texts, List<double[]> loose, List<double[]> tight,
        List<sbyte> quarter, List<bool> gen, List<short> weight, List<double> sizes, List<double[]?> origins, List<string> fonts,
        List<int> flags, List<int> fills, int unmapped)
    {
        int n = texts.Count;
        float[][] lpx = ToPx(a, loose), tpx = ToPx(a, tight);
        var size = new float[n];
        for (int i = 0; i < n; i++)
        {
            float s = (float)sizes[i];
            float across = quarter[i] % 2 != 0 ? lpx[i][2] - lpx[i][0] : lpx[i][3] - lpx[i][1];
            float tacross = quarter[i] % 2 != 0 ? tpx[i][2] - tpx[i][0] : tpx[i][3] - tpx[i][1];
            size[i] = s > 0 ? s : NpMax(across, tacross);
        }

        for (int i = 0; i < n; i++)
        {
            bool rebuild = (origins[i] is not null && size[i] > 0) || (lpx[i][2] - lpx[i][0]) < 0.5f || (lpx[i][3] - lpx[i][1]) < 0.5f;
            if (!rebuild) continue;
            double s = size[i];
            double tx0 = tpx[i][0], ty0 = tpx[i][1], tx1 = tpx[i][2], ty1 = tpx[i][3];
            double o0, o1;
            if (origins[i] is { } o) (o0, o1) = (o[0], o[1]);
            else (o0, o1) = ((tx0 + tx1) / 2, (ty0 + ty1) / 2);
            lpx[i] = quarter[i] switch
            {
                0 => Box.Of(PyMin(tx0, o0), o1 - 0.8 * s, PyMax(tx1, o0), o1 + 0.25 * s),
                2 => Box.Of(PyMin(tx0, o0), o1 - 0.25 * s, PyMax(tx1, o0), o1 + 0.8 * s),
                1 => Box.Of(o0 - 0.25 * s, PyMin(ty0, o1), o0 + 0.8 * s, PyMax(ty1, o1)),
                3 => Box.Of(o0 - 0.8 * s, PyMin(ty0, o1), o0 + 0.25 * s, PyMax(ty1, o1)),
                _ => Box.Of(PyMin(tx0, o0 - 0.5 * s), PyMin(ty0, o1 - 0.5 * s), PyMax(tx1, o0 + 0.5 * s), PyMax(ty1, o1 + 0.5 * s)),
            };
        }

        var origin = new float[n][];
        for (int i = 0; i < n; i++)
            origin[i] = origins[i] is { } o ? [(float)o[0], (float)o[1]] : [float.NaN, float.NaN];
        return new Chars
        {
            Text = texts, Loose = lpx, Tight = tpx, Size = size, Quarter = [.. quarter], Generated = [.. gen], Weight = [.. weight],
            Invisible = new bool[n], Unmapped = unmapped, Font = fonts, Flags = [.. flags], Origin = origin, Fill = [.. fills],
        };
    }

    // _finish_chars.to_px: (l, b, r, t) boxes in points -> float32 pixel boxes over their four corners
    private static float[][] ToPx(double[] a, List<double[]> boxes)
    {
        var out_ = new float[boxes.Count][];
        for (int i = 0; i < boxes.Count; i++)
        {
            double[] b = boxes[i];
            (double[] px, double[] py) = Corners(a, b[0], b[1], b[2], b[3]);
            out_[i] = [(float)NpMinAll(px), (float)NpMinAll(py), (float)NpMaxAll(px), (float)NpMaxAll(py)];
        }

        return out_;
    }

    private static double NpMinAll(double[] v)
    {
        double m = v[0];
        for (int k = 1; k < v.Length; k++) m = double.IsNaN(m) || double.IsNaN(v[k]) ? double.NaN : Math.Min(m, v[k]);
        return m;
    }

    private static double NpMaxAll(double[] v)
    {
        double m = v[0];
        for (int k = 1; k < v.Length; k++) m = double.IsNaN(m) || double.IsNaN(v[k]) ? double.NaN : Math.Max(m, v[k]);
        return m;
    }

    /// <summary><c>pdfpage._drawn</c>: whether each character shows on the rendered page (spaces count as drawn).</summary>
    internal static bool[] Drawn(GrayImage gray, Chars ch)
    {
        int H = gray.Height, W = gray.Width;
        byte[] px = gray.Pixels;
        var out_ = new bool[ch.Count];
        Array.Fill(out_, true);
        for (int i = 0; i < ch.Count; i++)
        {
            if (PyUnicode.IsSpace(ch.Text[i]) && ch.Text[i].Length > 0) continue;
            float[] t = ch.Tight[i];
            float x0 = t[0], y0 = t[1], x1 = t[2], y1 = t[3];
            float cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
            if (!(0 <= cx && cx < W && 0 <= cy && cy < H))
            {
                out_[i] = false;
                continue;
            }

            int a0 = Math.Max((int)x0 - 1, 0), b0 = Math.Max((int)y0 - 1, 0);
            int a1 = Math.Min((int)MathF.Ceiling(x1) + 1, W), b1 = Math.Min((int)MathF.Ceiling(y1) + 1, H);
            if (a1 <= a0 || b1 <= b0) continue;
            int mn = 255, mx = 0;
            for (int y = b0; y < b1; y++)
            {
                ReadOnlySpan<byte> row = px.AsSpan(y * W + a0, a1 - a0);
                mn = Math.Min(mn, System.Numerics.Tensors.TensorPrimitives.Min(row));
                mx = Math.Max(mx, System.Numerics.Tensors.TensorPrimitives.Max(row));
            }

            out_[i] = mx - mn >= MinContrast;
        }

        return out_;
    }

    /// <summary>
    /// <c>pdfpage.load_page(pdf, index, dpi, render)</c>: render the page to grayscale and read its text layer, both in
    /// the pixel frame of the rendered page (its /Rotate applied). <paramref name="render"/> false: no image (gray is
    /// 1 x 1) and no drawn check. <paramref name="keepShrikeRaw"/>: keep pdfium's raw per-character answers in
    /// <see cref="Chars.ShrikeRaw"/> for the marks pass (Python does so only with its native helper library built;
    /// without it, as in the reference environment, the marks pass re-reads the page).
    /// </summary>
    public static RenderedPage LoadPage(PdfDocument pdf, int index, double dpi = 200.0, bool render = true, bool keepShrikeRaw = false)
    {
        using Pdf.PdfPage page = pdf.GetPage(index);
        lock (P.Lock)
        {
            double wPt = page.Width, hPt = page.Height;   // as displayed (rotation applied)
            double scale = dpi / 72.0;
            scale = Math.Min(scale, Math.Sqrt(MaxPixels / Math.Max(wPt * hPt, 1.0)));
            GrayImage gray;
            int W, H;
            if (render)
            {
                gray = page.Render(scale);
                (H, W) = (gray.Height, gray.Width);
            }
            else
            {
                W = (int)Math.Ceiling(wPt * scale);
                H = (int)Math.Ceiling(hPt * scale);
                gray = new GrayImage(1, 1, [255]);
            }

            IntPtr h = page.Handle;
            double[] a = Affine(h, W, H);
            Chars chars = ReadChars(h, a, keepShrikeRaw, wPt, hPt);
            List<PageObject> objs = Objects(h, a);
            if (render && chars.Count > 0)
            {
                bool[] drawn = Drawn(gray, chars);
                if (drawn.Contains(false))
                {
                    // BLANK_TRUST: pdfium rendered the page blank while the layer holds plenty of text
                    int ns = 0, nsDrawn = 0;
                    for (int i = 0; i < chars.Count; i++)
                    {
                        if (PyUnicode.IsSpace(chars.Text[i]) && chars.Text[i].Length > 0) continue;
                        ns++;
                        if (drawn[i]) nsDrawn++;
                    }

                    if (ns >= 100 && (double)nsDrawn / ns < 0.05)
                    {
                        long dark = 0;
                        foreach (byte v in gray.Pixels.AsSpan(0, gray.Width * gray.Height)) if (v < 200) dark++;
                        if ((double)dark / ((long)gray.Width * gray.Height) < 0.0005) Array.Fill(drawn, true);
                    }
                }

                for (int i = 0; i < chars.Count; i++) chars.Invisible[i] |= !drawn[i];
                List<float[]> inv = InvisibleRects(objs);
                if (inv.Count > 0)
                {
                    for (int i = 0; i < chars.Count; i++)
                    {
                        float cx = (chars.Tight[i][0] + chars.Tight[i][2]) / 2, cy = (chars.Tight[i][1] + chars.Tight[i][3]) / 2;
                        foreach (float[] r in inv)
                        {
                            if (r[0] <= cx && cx <= r[2] && r[1] <= cy && cy <= r[3])
                            {
                                chars.Invisible[i] = true;
                                break;
                            }
                        }
                    }
                }
            }

            (float[][] rules, int[] ruleFill, float[][] vrules, int[] vruleFill) = Rules(a, objs);
            var ib = new List<double[]>();
            (double imageArea, double[]? imageBox) = Images(h, a, W, H, ib, render ? chars : null, objs);
            List<Checkbox> cbs = Checkboxes(h, a, scale, objs);
            return new RenderedPage
            {
                Gray = gray, Scale = scale, Chars = chars, Rotation = page.Rotation, ImageArea = imageArea, ImageBox = imageBox,
                ImageBoxes = ib, Rules = rules, RuleFill = ruleFill, VRules = vrules, VRuleFill = vruleFill, Checkboxes = cbs,
                PageSize = (wPt, hPt),
            };
        }
    }
}
