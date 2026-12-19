using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;
using NanoOcr.Imaging;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>
/// The module-level helpers of <c>pipeline.py</c> that no area had ported: character tests, the stray-Han filter, the RTL
/// mirror, OCR word boxes, turning / deskewing boxes back, figure blocks for embedded images, the outline-text test and the
/// check-box tokens. (Python module <c>pipeline</c>; the class is not called <c>Pipeline</c> because
/// <c>NanoOcr.Pipeline</c> is a namespace.)
/// </summary>
public static partial class PipelineOps
{
    // ------------------------------------------------------------------ constants (pipeline.py, defaults)

    /// <summary><c>DPI</c>: PDF pages are rendered (and their boxes given) at this resolution.</summary>
    public const double Dpi = 200.0;
    public const int MinLayerChars = 30;
    public const double MaxBadShare = 0.05;
    public const double IndicBad = 0.005;
    public const double IndicShare = 0.3;
    public const double ImageAreaOcr = 0.02;
    public const double HybCrop = 0.8;
    public const double MinConf = 0.3;
    public const int OrientLines = 16;
    public const int OrientCrop = 384;
    public const double OrientSure = 0.9;
    public const double OrientMin = 0.6;
    public const double OrientMargin = 0.2;
    public const double OrientQSure = 0.4;
    public const double OrientQSkip = 6.0;
    public const double OnetSure = 0.5;
    public const double OnetDown = 0.8, OnetUp = 0.2, OnetMargin = 0.15;
    public const int MathWin = 300;
    public const double MathV1Thr = 0.20;
    public const double MathV1Conf = 0.70;
    public const double MathV1Margin = 0.15;
    public const int PropCues = 6;
    public const int PropMax = 30;
    public const double InlThr = 0.40;
    public const double InlConf = 0.80;
    public const int InlCues = 3;
    public const double InlLConf = 0.90;
    public static readonly HashSet<string> InlBlocks = ["text", "list", "footnote"];
    public const double DualPolGain = 0.05;
    public const double TallMul = 1.3;
    public const double RtlMirror = 0.55;
    public const double StampImage = 0.5;
    public const int StampChars = 400;
    public const double StrayHanShare = 0.03;
    public const int StrayHanMin = 200;
    public const double CipherCer = 0.4;
    public const int OutlineMin = 600;
    public const int OutlineRows = 8;
    public const double FigMin = 0.002, FigMax = 0.85, FigSide = 0.02;
    public const double HwLayoutLMax = 0.3;

    // ------------------------------------------------------------------ characters

    /// <summary><c>is_pdf</c>: the file starts with the PDF signature.</summary>
    public static bool IsPdf(string path) => Pdf.PdfDocument.IsPdf(path);

    private static int Cp(string c) => c.Length == 0 ? 0 : char.IsHighSurrogate(c[0]) && c.Length > 1 ? char.ConvertToUtf32(c[0], c[1]) : c[0];

    /// <summary><c>_bad_char</c>: the replacement character, private use, unassigned, or a control code other than tab / CR / LF.</summary>
    public static bool BadChar(string c)
    {
        if (c == "\ufffd") return true;
        int o = Cp(c);
        string cat = PyUnicode.Category(o);
        return cat is "Co" or "Cn" || (cat == "Cc" && o is not ('\t' or '\r' or '\n'));
    }

    /// <summary><c>_unmapped</c>.</summary>
    public static bool Unmapped(string c) => c == "\x00" || BadChar(c);

    /// <summary><c>_han</c> / <c>_HAN_RE</c>: Han or kana.</summary>
    public static bool Han(int o) =>
        (o >= 0x3040 && o <= 0x30FF) || (o >= 0x3400 && o <= 0x9FFF) || (o >= 0xF900 && o <= 0xFAFF) || (o >= 0x20000 && o <= 0x2FA1F);

    /// <summary><c>_ideograph</c> (the same ranges as <see cref="Han"/>).</summary>
    public static bool Ideograph(int o) => Han(o);

    internal static int HanCount(string s)
    {
        int n = 0;
        foreach (Rune r in s.EnumerateRunes()) if (Han(r.Value)) n++;
        return n;
    }

    internal static bool HasHan(string s)
    {
        foreach (Rune r in s.EnumerateRunes()) if (Han(r.Value)) return true;
        return false;
    }

    /// <summary><c>_HAN_RE.sub("", s)</c>.</summary>
    internal static string RemoveHan(string s)
    {
        if (!HasHan(s)) return s;
        var sb = new StringBuilder(s.Length);
        foreach (Rune r in s.EnumerateRunes()) if (!Han(r.Value)) sb.Append(r.ToString());
        return sb.ToString();
    }

    internal static int CountAlpha(string s)
    {
        int n = 0;
        foreach (Rune r in s.EnumerateRunes()) if (PyUnicode.IsAlpha(r.Value)) n++;
        return n;
    }

    /// <summary><c>re.sub(r"\s{2,}", " ", s)</c>.</summary>
    internal static string CollapseSpaces(string s)
    {
        var sb = new StringBuilder(s.Length);
        int run = 0;
        var runText = new StringBuilder();
        foreach (Rune r in s.EnumerateRunes())
        {
            if (PyUnicode.IsSpace(r.Value))
            {
                run++;
                runText.Append(r.ToString());
                continue;
            }

            if (run > 0) sb.Append(run >= 2 ? " " : runText.ToString());
            run = 0;
            runText.Clear();
            sb.Append(r.ToString());
        }

        if (run > 0) sb.Append(run >= 2 ? " " : runText.ToString());
        return sb.ToString();
    }

    /// <summary>Python's <c>s.strip(chars)</c>.</summary>
    internal static string StripChars(string s, string chars)
    {
        int[] cps = Py.CodePoints(s);
        var set = new HashSet<int>(Py.CodePoints(chars));
        int a = 0, b = cps.Length;
        while (a < b && set.Contains(cps[a])) a++;
        while (b > a && set.Contains(cps[b - 1])) b--;
        return a == 0 && b == cps.Length ? s : Py.FromCodePoints(cps[a..b]);
    }

    internal static int Len(string s) => Py.CodePoints(s).Length;

    /// <summary><c>_stray_han_page</c>: almost no Han / kana on the page, but some in its OCR lines.</summary>
    public static bool StrayHanPage(IReadOnlyList<Seg> segs)
    {
        int han = 0;
        foreach (Seg sg in segs) han += HanCount(sg.Text);
        if (han == 0) return false;
        bool ocrHan = segs.Any(sg => sg.Source == "ocr" && HasHan(sg.Text));
        int letters = 0;
        foreach (Seg sg in segs) letters += CountAlpha(sg.Text);
        return ocrHan && letters >= StrayHanMin && han < StrayHanShare * letters;
    }

    /// <summary><c>_drop_stray_han</c>.</summary>
    public static List<Seg> DropStrayHan(List<Seg> segs)
    {
        if (!StrayHanPage(segs)) return segs;
        var out_ = new List<Seg>();
        foreach (Seg sg in segs)
        {
            if (sg.Source != "ocr" || !HasHan(sg.Text))
            {
                out_.Add(sg);
                continue;
            }

            string t = PyUnicode.Strip(CollapseSpaces(RemoveHan(sg.Text)));
            if (t.Length == 0) continue;
            var ws = sg.Words.Select(w => new Word(w.Box, RemoveHan(w.Text))).Where(w => w.Text.Length > 0).ToList();
            Seg c = sg.Clone();
            c.Text = t;
            c.Words = ws;
            out_.Add(c);
        }

        return out_;
    }

    /// <summary><c>_rtl_letters</c>: share of a page's letters in the RTL ranges.</summary>
    public static double RtlLetters(IReadOnlyList<Seg> segs)
    {
        int n = 0, r = 0;
        foreach (Seg sg in segs)
        {
            if (PyUnicode.IsAscii(sg.Text))
            {
                n += CountAlpha(sg.Text);
                continue;
            }

            foreach (Rune ru in sg.Text.EnumerateRunes())
            {
                if (!PyUnicode.IsAlpha(ru.Value)) continue;
                n++;
                int o = ru.Value;
                if ((o >= 0x0590 && o <= 0x08FF) || (o >= 0xFB1D && o <= 0xFDFF) || (o >= 0xFE70 && o <= 0xFEFF)) r++;
            }
        }

        return r / (double)Math.Max(1, n);
    }

    /// <summary><c>_mirror_box</c>.</summary>
    public static float[] MirrorBox(float[] b, int W)
    {
        var c = (float[])b.Clone();
        double x0 = b[0], x1 = b[2];
        c[0] = (float)(W - x1);
        c[2] = (float)(W - x0);
        return c;
    }

    /// <summary><c>_mirror_seg</c>.</summary>
    public static Seg MirrorSeg(Seg sg, int W)
    {
        Seg c = sg.Clone();
        c.Box = MirrorBox(sg.Box, W);
        c.Words = [.. sg.Words.Select(w => new Word(MirrorBox(w.Box, W), w.Text))];
        c.WLoose = [.. sg.WLoose.Select(l => MirrorBox(l, W))];
        c.WSpaced = sg.WSpaced is null ? null : [.. sg.WSpaced.Select(w => new Word(MirrorBox(w.Box, W), w.Text))];
        return c;
    }

    internal static bool CjkCp(int o) => (o >= 0x3040 && o <= 0x9FFF) || (o >= 0xAC00 && o <= 0xD7AF);

    /// <summary><c>_cjk_share</c>.</summary>
    public static double CjkShare(string text)
    {
        int n = 0, c = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            if (!PyUnicode.IsSpace(r.Value)) n++;
            if (CjkCp(r.Value)) c++;
        }

        return c / (double)Math.Max(1, n);
    }

    internal static int CjkCount(string text)
    {
        int c = 0;
        foreach (Rune r in text.EnumerateRunes()) if (CjkCp(r.Value)) c++;
        return c;
    }

    // ------------------------------------------------------------------ OCR words

    /// <summary>
    /// <c>_ocr_words</c>: word boxes of an OCR line from its characters' positions (crop pixels -> page x), each padded
    /// by half the pitch; Han / kana characters are words of their own when <paramref name="ideographs"/>.
    /// </summary>
    public static List<Word> OcrWords(string text, IReadOnlyList<double> xs, double x0, double sx, float[] box, bool ideographs = true)
    {
        int[] cps = Py.CodePoints(text);
        if (xs.Count != cps.Length || cps.Length == 0) return [new Word(Box.Copy(box), text)];
        var px = new double[xs.Count];
        for (int i = 0; i < px.Length; i++) px[i] = x0 + xs[i] * sx;
        double pitch;
        if (px.Length > 1)
        {
            var d = new double[px.Length - 1];
            for (int i = 0; i < d.Length; i++) d[i] = Math.Abs(px[i + 1] - px[i]);
            pitch = FastNp.Median(d);
        }
        else
        {
            pitch = (double)(box[3] - box[1]) * 0.5;
        }

        pitch = Math.Max(pitch, 1.0);
        var out_ = new List<Word>();
        var cur = new List<(int C, double X)>();

        void Flush()
        {
            if (cur.Count == 0) return;
            string wt = Py.FromCodePoints(cur.Select(c => c.C));
            double xa = cur.Min(c => c.X) - pitch / 2, xb = cur.Max(c => c.X) + pitch / 2;
            out_.Add(new Word([(float)xa, box[1], (float)xb, box[3]], wt));
            cur.Clear();
        }

        for (int i = 0; i <= cps.Length; i++)
        {
            if (i == cps.Length || cps[i] == ' ')
            {
                Flush();
            }
            else if (ideographs && Ideograph(cps[i]))
            {
                Flush();
                cur.Add((cps[i], px[i]));
                Flush();
            }
            else
            {
                cur.Add((cps[i], px[i]));
            }
        }

        return out_;
    }

    /// <summary><c>_spaced</c>: the segment with its space-split words.</summary>
    public static Seg Spaced(Seg seg)
    {
        if (seg.WSpaced is null) return seg;
        Seg c = seg.Clone();
        c.Words = seg.WSpaced;
        return c;
    }

    // ------------------------------------------------------------------ geometry

    /// <summary><c>_turn_back</c>: a page read turned k quarters mapped back to the frame as displayed (W0 x H0).</summary>
    public static void TurnBack(Page page, int k, int W0, int H0)
    {
        int back = (4 - k) % 4, W = page.Width, H = page.Height;
        foreach (Seg s in page.Segs)
        {
            s.Box = PdfPage.TurnBox(s.Box, back, W, H);
            s.Words = [.. s.Words.Select(w => new Word(PdfPage.TurnBox(w.Box, back, W, H), w.Text))];
            s.WLoose = [];
            s.Quarter = s.Quarter >= 0 ? (s.Quarter + k) % 4 : s.Quarter;
        }

        foreach (Block b in page.Blocks) b.Box = PdfPage.TurnBox(b.Box, back, W, H);
        page.Width = W0;
        page.Height = H0;
        page.Rotation = 90 * k;
    }

    /// <summary><c>_skew_back</c>: boxes of a page read straightened by <paramref name="a"/> degrees mapped back.</summary>
    public static void SkewBack(Page page, double a)
    {
        int W = page.Width, H = page.Height;
        double[] M = Cv.GetRotationMatrix2D(W / 2.0, H / 2.0, -a, 1.0);

        float[] Back(float[] b)
        {
            double qx0 = double.PositiveInfinity, qy0 = double.PositiveInfinity, qx1 = double.NegativeInfinity, qy1 = double.NegativeInfinity;
            ReadOnlySpan<(float X, float Y)> pts = [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])];
            foreach (var (x, y) in pts)
            {
                double qx = x * M[0] + y * M[1] + M[2];
                double qy = x * M[3] + y * M[4] + M[5];
                qx0 = Math.Min(qx0, qx); qx1 = Math.Max(qx1, qx);
                qy0 = Math.Min(qy0, qy); qy1 = Math.Max(qy1, qy);
            }

            var o = (float[])b.Clone();
            o[0] = (float)Math.Max(0.0, qx0);
            o[1] = (float)Math.Max(0.0, qy0);
            o[2] = (float)Math.Min(W, qx1);
            o[3] = (float)Math.Min(H, qy1);
            return o;
        }

        foreach (Seg sg in page.Segs)
        {
            sg.Box = Back(sg.Box);
            sg.Words = [.. sg.Words.Select(w => new Word(Back(w.Box), w.Text))];
        }

        foreach (Block bl in page.Blocks) bl.Box = Back(bl.Box);
    }

    /// <summary>numpy's slice bounds <c>[a:b]</c> on an axis of length n.</summary>
    internal static (int A, int B) SliceBounds(long a, long b, int n)
    {
        if (a < 0) a = Math.Max(0, n + a);
        if (b < 0) b = Math.Max(0, n + b);
        a = Math.Min(a, n);
        b = Math.Min(b, n);
        return ((int)a, (int)Math.Max(a, b));
    }

    /// <summary><c>gray[y0:y1, x0:x1]</c> (a copy, numpy slicing semantics).</summary>
    public static GrayImage Slice(GrayImage g, long y0, long y1, long x0, long x1)
    {
        var (ya, yb) = SliceBounds(y0, y1, g.Height);
        var (xa, xb) = SliceBounds(x0, x1, g.Width);
        var o = new GrayImage(xb - xa, yb - ya);
        for (int y = ya; y < yb; y++) g.Row(y).Slice(xa, xb - xa).CopyTo(o.Row(y - ya));
        return o;
    }

    /// <summary><c>np.ascontiguousarray(gray[:, ::-1])</c>.</summary>
    public static GrayImage FlipH(GrayImage g)
    {
        var o = new GrayImage(g.Width, g.Height);
        for (int y = 0; y < g.Height; y++)
        {
            g.Row(y).CopyTo(o.Row(y));
            o.Row(y).Reverse();
        }

        return o;
    }

    // ------------------------------------------------------------------ figures

    /// <summary><c>_image_figures</c>: text-less figure blocks for the embedded images of a born-digital page.</summary>
    public static void ImageFigures(Page page, IReadOnlyList<double[]> boxes)
    {
        double W = page.Width, H = page.Height, A = W * H;
        var bs = new List<double[]>();
        foreach (double[] bb in boxes)
        {
            double x0 = bb[0], y0 = bb[1], x1 = bb[2], y1 = bb[3];
            double w = x1 - x0, h = y1 - y0;
            if (w < FigSide * W || h < FigSide * H || w * h < FigMin * A) continue;
            bs.Add([x0, y0, x1, y1]);
        }

        bool merged = true;
        while (merged && bs.Count > 1)
        {
            merged = false;
            for (int i = 0; i < bs.Count && !merged; i++)
            {
                for (int j = i + 1; j < bs.Count; j++)
                {
                    double[] a = bs[i], b = bs[j];
                    double ix = Math.Min(a[2], b[2]) - Math.Max(a[0], b[0]), iy = Math.Min(a[3], b[3]) - Math.Max(a[1], b[1]);
                    double small = Math.Min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]));
                    bool overlap = ix > 0 && iy > 0 && ix * iy >= 0.5 * small;
                    bool tileV = Math.Abs(ix) <= 2 && Math.Abs(a[1] - b[1]) <= 2 && Math.Abs(a[3] - b[3]) <= 2;
                    bool tileH = Math.Abs(iy) <= 2 && Math.Abs(a[0] - b[0]) <= 2 && Math.Abs(a[2] - b[2]) <= 2;
                    if (overlap || (tileV && ix > -3) || (tileH && iy > -3))
                    {
                        bs[i] = [PyMin(a[0], b[0]), PyMin(a[1], b[1]), PyMax(a[2], b[2]), PyMax(a[3], b[3])];
                        bs.RemoveAt(j);
                        merged = true;
                        break;
                    }
                }
            }
        }

        foreach (double[] b in bs)
        {
            double area = (b[2] - b[0]) * (b[3] - b[1]);
            if (area > FigMax * A) continue;
            double ocrTxt = 0;
            foreach (Seg sg in page.Segs)
            {
                if (sg.Source != "ocr") continue;
                ocrTxt += Math.Max(0.0, Math.Min(b[2], sg.Box[2]) - Math.Max(b[0], sg.Box[0]))
                          * Math.Max(0.0, Math.Min(b[3], sg.Box[3]) - Math.Max(b[1], sg.Box[1]));
            }

            if (ocrTxt >= 0.15 * area) continue;
            bool covered = false;
            foreach (Block bl in page.Blocks)
            {
                if (bl.Label is not ("table" or "figure")) continue;
                double ix = Math.Max(0.0, Math.Min(b[2], bl.Box[2]) - Math.Max(b[0], bl.Box[0]));
                double iy = Math.Max(0.0, Math.Min(b[3], bl.Box[3]) - Math.Max(b[1], bl.Box[1]));
                if (ix * iy >= 0.8 * area)
                {
                    covered = true;
                    break;
                }
            }

            if (covered) continue;
            var fig = new Block("figure", [], [(float)b[0], (float)b[1], (float)b[2], (float)b[3]]);
            int k = page.Blocks.FindIndex(bl => bl.Box[1] > b[1]);
            page.Blocks.Insert(k < 0 ? page.Blocks.Count : k, fig);
        }
    }

    /// <summary>Python's <c>min(a, b)</c> (the first on a tie).</summary>
    internal static double PyMin(double a, double b) => b < a ? b : a;

    /// <summary>Python's <c>max(a, b)</c> (the first on a tie).</summary>
    internal static double PyMax(double a, double b) => b > a ? b : a;

    // ------------------------------------------------------------------ outline text

    /// <summary>
    /// <c>_outline_text</c>: body text drawn as vector outlines: many glyph-sized ink blobs left after the layer's glyphs,
    /// image objects and rules are masked out, in at least OUTLINE_ROWS text rows.
    /// </summary>
    public static bool OutlineText(GrayImage gray, Chars ch, IReadOnlyList<int> vis, RenderedPage pg)
    {
        int Hh = (gray.Height + 1) / 2, Wh = (gray.Width + 1) / 2;
        var ink = new byte[Hh * Wh];
        for (int y = 0; y < Hh; y++)
        {
            ReadOnlySpan<byte> row = gray.Row(2 * y);
            for (int x = 0; x < Wh; x++) ink[y * Wh + x] = row[2 * x] < 140 ? (byte)1 : (byte)0;
        }

        if (ch.Count > 0)
        {
            var d = new int[(Hh + 1) * (Wh + 1)];
            for (int i = 0; i < ch.Count; i++)
            {
                float[] t = ch.Tight[i];
                long FD(float v) => (long)Math.Floor((double)(long)(double)v / 2.0);
                long ys0 = Math.Clamp(FD(t[1]) - 1, 0, Hh), ys1 = Math.Clamp(FD(t[3]) + 2, 0, Hh);
                long xs0 = Math.Clamp(FD(t[0]) - 1, 0, Wh), xs1 = Math.Clamp(FD(t[2]) + 2, 0, Wh);
                if (ys1 <= ys0 || xs1 <= xs0) continue;
                d[ys0 * (Wh + 1) + xs0]++;
                d[ys0 * (Wh + 1) + xs1]--;
                d[ys1 * (Wh + 1) + xs0]--;
                d[ys1 * (Wh + 1) + xs1]++;
            }

            for (int y = 0; y <= Hh; y++)
                for (int x = 1; x <= Wh; x++) d[y * (Wh + 1) + x] += d[y * (Wh + 1) + x - 1];
            for (int y = 1; y <= Hh; y++)
                for (int x = 0; x <= Wh; x++) d[y * (Wh + 1) + x] += d[(y - 1) * (Wh + 1) + x];
            for (int y = 0; y < Hh; y++)
                for (int x = 0; x < Wh; x++)
                    if (d[y * (Wh + 1) + x] > 0) ink[y * Wh + x] = 0;
        }

        foreach (double[] b in pg.ImageBoxes)
        {
            var (ya, yb) = SliceBounds(Math.Max(0, FloorDiv((long)b[1], 2)), FloorDiv((long)b[3], 2) + 1, Hh);
            var (xa, xb) = SliceBounds(Math.Max(0, FloorDiv((long)b[0], 2)), FloorDiv((long)b[2], 2) + 1, Wh);
            for (int y = ya; y < yb; y++) ink.AsSpan(y * Wh + xa, xb - xa).Clear();
        }

        if (!ink.AsSpan().ContainsAnyExcept((byte)0)) return false;
        ConnectedComponents.Result cc = ConnectedComponents.WithStats(ink, Wh, Hh, 8);
        if (cc.Count < OutlineMin) return false;
        var hs = new List<double>();
        foreach (int i in vis)
            if (PyUnicode.IsAlnum(ch.Text[i])) hs.Add((double)(ch.Tight[i][3] - ch.Tight[i][1]) / 2);
        double h = hs.Count > 0 ? Py.Median(hs.ToArray()) : 10.0;
        h = Math.Min(Math.Max(h, 4.0), 40.0);
        var ys = new List<double>();
        var xs = new List<double>();
        for (int i = 1; i < cc.Count; i++)
        {
            var s = cc.Stats[i];
            if (s.Height >= 0.4 * h && s.Height <= 2.5 * h && s.Width <= 3.0 * h && s.Area >= 4)
            {
                ys.Add(cc.Centroids[i].Y);
                xs.Add(cc.Centroids[i].X);
            }
        }

        if (ys.Count < OutlineMin) return false;
        var bins = ys.Select(y => Math.Floor(y / (0.6 * h))).ToArray();
        int rows = 0;
        foreach (double bv in bins.Distinct().Order())
        {
            var xx = Enumerable.Range(0, bins.Length).Where(i => bins[i] == bv).Select(i => xs[i]).Order().ToArray();
            if (xx.Length < 8) continue;
            int best = 1, run = 1;
            for (int i = 1; i < xx.Length; i++)
            {
                run = xx[i] - xx[i - 1] < 2.0 * h ? run + 1 : 1;
                best = Math.Max(best, run);
            }

            if (best >= 8) rows++;
            if (rows >= OutlineRows) return true;
        }

        return false;
    }

    internal static long FloorDiv(long a, long b) => (long)Math.Floor(a / (double)b);

    // ------------------------------------------------------------------ check boxes

    private static readonly HashSet<string> BoxEmpty = ["☐", "□", "◻", "❏", "❑", "❒", "▢"];
    private static readonly HashSet<string> BoxChecked = ["☑", "☒", "⊠", "⌧"];
    private static readonly HashSet<string> MarksSet = ["✓", "✔", "✗", "✘", "x", "X"];
    private static readonly HashSet<string> Wd2Empty = ["£"], Wd2Checked = ["R", "T"], Wd2Marks = ["P", "O"];

    /// <summary>Whether the page has a check-box glyph (the gate before <see cref="CheckboxTokens"/>).</summary>
    public static bool HasBoxGlyph(Chars ch) => ch.Text.Any(c => BoxEmpty.Contains(c) || BoxChecked.Contains(c) || c == "\u00a3");

    private sealed class CbBox(double x0, double y0, double x1, double y1, bool? st, string kind)
    {
        public double X0 = x0, Y0 = y0, X1 = x1, Y1 = y1;
        public bool? St = st;
        public readonly string Kind = kind;
    }

    /// <summary>A check-box plan entry: tokens before / after a word and the word's dropped mark glyphs.</summary>
    public sealed record CbPlan(string Pre, string Post, HashSet<int> Dropped);

    /// <summary>
    /// <c>_checkbox_tokens</c>: form check boxes as "[ ]" / "[x]" on the nearest word of the box's line -> the plan
    /// {word: (pre, post, dropped char ids)}.
    /// </summary>
    public static Dictionary<TextLines.Word, CbPlan> CheckboxTokens(List<TextLines.Segment> tsegs, Chars ch, IReadOnlyList<Checkbox> boxes)
    {
        List<string> fnt = ch.Font;
        List<string> txt = ch.Text;
        List<TextLines.Word> words = [.. tsegs.SelectMany(sg => sg.Words)];
        var owner = new Dictionary<int, TextLines.Word>();
        foreach (var w in words) foreach (int c in w.Chars) owner[c] = w;
        List<CbBox> bxs = [.. boxes.Select(b => new CbBox(b.X0, b.Y0, b.X1, b.Y1, b.State, "path"))];
        var drop = new HashSet<int>();
        foreach (var w in words)
        {
            foreach (int c in w.Chars)
            {
                string t = txt[c];
                bool wd2 = fnt.Count > 0 && LayerFixes.IsWd2Font(fnt[c]);
                if (BoxEmpty.Contains(t) || BoxChecked.Contains(t) || (wd2 && (Wd2Empty.Contains(t) || Wd2Checked.Contains(t))))
                {
                    bool st = BoxChecked.Contains(t) || (wd2 && Wd2Checked.Contains(t));
                    float[] g = ch.Tight[c];
                    CbBox? hit = bxs.FirstOrDefault(b => Math.Min(g[2], b.X1) - Math.Max(g[0], b.X0) > 0 && Math.Min(g[3], b.Y1) - Math.Max(g[1], b.Y0) > 0);
                    if (hit is not null) hit.St = st ? true : hit.St;
                    else bxs.Add(new CbBox(g[0], g[1], g[2], g[3], st, "glyph"));
                    drop.Add(c);
                }
            }
        }

        if (bxs.Count == 0) return new(ReferenceEqualityComparer.Instance);

        bool Comb(CbBox b)
        {
            double w = b.X1 - b.X0, h = b.Y1 - b.Y0;
            return bxs.Any(o => o.Kind == "path" && !ReferenceEquals(o, b) && Math.Abs((o.Y0 + o.Y1) / 2 - (b.Y0 + b.Y1) / 2) < 0.25 * h
                                && ((0 <= o.X0 - b.X1 && o.X0 - b.X1 < 0.5 * w) || (0 <= b.X0 - o.X1 && b.X0 - o.X1 < 0.5 * w)));
        }

        var keep = new List<CbBox>();
        int n = txt.Count;
        var cxs = new float[n];
        var cys = new float[n];
        var ok = new bool[n];
        for (int c = 0; c < n; c++)
        {
            cxs[c] = (ch.Tight[c][0] + ch.Tight[c][2]) / 2;
            cys[c] = (ch.Tight[c][1] + ch.Tight[c][3]) / 2;
            ok[c] = !PyUnicode.IsSpace(txt[c]) && !ch.Invisible[c] && !drop.Contains(c);
        }

        foreach (CbBox b in bxs)
        {
            if (b.Kind == "path" && b.St is null && Comb(b)) continue;
            double w = b.X1 - b.X0, h = b.Y1 - b.Y0;
            float ex0 = (float)(b.X0 - 0.2 * w), ey0 = (float)(b.Y0 - 0.2 * h), ex1 = (float)(b.X1 + 0.2 * w), ey1 = (float)(b.Y1 + 0.2 * h);
            var marks = new List<int>();
            bool cell = false;
            for (int c = 0; c < n; c++)
            {
                if (!(ok[c] && cxs[c] >= ex0 && cxs[c] <= ex1 && cys[c] >= ey0 && cys[c] <= ey1)) continue;
                string t = txt[c];
                bool wd2 = fnt.Count > 0 && LayerFixes.IsWd2Font(fnt[c]);
                bool solo = owner.TryGetValue(c, out var ow) && ow.Chars.Count == 1;
                if ((MarksSet.Contains(t) && (!"xX".Contains(t, StringComparison.Ordinal) || solo)) || (wd2 && Wd2Marks.Contains(t))) marks.Add(c);
                else if (PyUnicode.IsAlnum(t)) cell = true;
            }

            if (cell) continue;
            if (marks.Count > 0)
            {
                b.St = true;
                drop.UnionWith(marks);
            }

            keep.Add(b);
        }

        var plan = new Dictionary<TextLines.Word, CbPlan>(ReferenceEqualityComparer.Instance);
        if (keep.Count == 0) return plan;
        var tokKeys = new List<(TextLines.Word W, string Side)>();
        var tok = new Dictionary<(TextLines.Word, string), List<(double X, string T)>>(new WordSideComparer());
        foreach (CbBox b in keep)
        {
            double h = b.Y1 - b.Y0, cy = (b.Y0 + b.Y1) / 2;
            (double Gap, string Side, TextLines.Word W)? best = null;
            foreach (var w in words)
            {
                if (w.Chars.All(drop.Contains) || PyUnicode.Strip(w.Text).Length == 0) continue;
                double wy0 = w.Box[1], wy1 = w.Box[3];
                if (Math.Min(wy1, b.Y1) - Math.Max(wy0, b.Y0) < 0.4 * Math.Min(wy1 - wy0, h) || !(wy0 - 0.5 * h <= cy && cy <= wy1 + 0.5 * h)) continue;
                double gr = w.Box[0] - b.X1, gl = b.X0 - w.Box[2];
                foreach (var (gap, side) in new[] { (gr, "pre"), (gl, "post") })
                    if (-0.3 * h <= gap && gap <= 6.0 * h && (best is null || gap < best.Value.Gap)) best = (gap, side, w);
            }

            if (best is null) continue;
            var key = (best.Value.W, best.Value.Side);
            if (!tok.TryGetValue(key, out var l))
            {
                tok[key] = l = [];
                tokKeys.Add(key);
            }

            l.Add((b.X0, b.St == true ? "[x]" : "[ ]"));
        }

        foreach (var key in tokKeys)
        {
            var ts = tok[key].OrderBy(t => t.X).ThenBy(t => t.T, StringComparer.Ordinal).ToList();
            string s_ = string.Join(" ", ts.Select(t => t.T));
            CbPlan p = plan.TryGetValue(key.W, out var e) ? e : new CbPlan("", "", []);
            plan[key.W] = key.Side == "pre"
                ? p with { Pre = PyUnicode.Strip(s_ + " " + p.Pre) }
                : p with { Post = PyUnicode.Strip(p.Post + " " + s_) };
        }

        foreach (var w in words)
        {
            var dd = w.Chars.Where(drop.Contains).ToHashSet();
            if (dd.Count > 0)
            {
                CbPlan p = plan.TryGetValue(w, out var e) ? e : new CbPlan("", "", []);
                plan[w] = p with { Dropped = dd };
            }
        }

        return plan;
    }

    private sealed class WordSideComparer : IEqualityComparer<(TextLines.Word, string)>
    {
        public bool Equals((TextLines.Word, string) x, (TextLines.Word, string) y) => ReferenceEquals(x.Item1, y.Item1) && x.Item2 == y.Item2;
        public int GetHashCode((TextLines.Word, string) o) => HashCode.Combine(System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(o.Item1), o.Item2);
    }

    /// <summary><c>_cb_pre_layout</c>: the check-box plan written into the text-layer words before layout.</summary>
    public static void CbPreLayout(List<TextLines.Segment> tsegs, Dictionary<TextLines.Word, CbPlan> plan, Chars ch)
    {
        foreach (var sg in tsegs)
        {
            bool hit = false;
            foreach (var w in sg.Words)
            {
                if (!plan.TryGetValue(w, out CbPlan? p)) continue;
                string bas = p.Dropped.Count > 0 ? string.Concat(w.Chars.Where(c => !p.Dropped.Contains(c)).Select(c => ch.Text[c])) : w.Text;
                w.Text = string.Join(" ", new[] { p.Pre, bas, p.Post }.Where(x => x.Length > 0));
                hit = true;
            }

            if (hit) sg.Text = string.Join(" ", sg.Words.Where(x => x.Text.Length > 0).Select(x => x.Text));
        }
    }

    // ------------------------------------------------------------------ math hold for marks

    [GeneratedRegex(@"\$\$.+?\$\$|\$[^$\n]+?\$", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    internal static partial Regex MathSpanRe();

    [GeneratedRegex("\x00M(\\d+)\x00", RegexOptions.CultureInvariant)]
    internal static partial Regex HeldRe();
}
