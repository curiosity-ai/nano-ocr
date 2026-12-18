using MynaOcr.Core;
using MynaOcr.Pipeline;
using MynaOcr.Pdf;
using P = MynaOcr.Pdf.Pdfium;

namespace MynaOcr;

/// <summary>A word of <c>shrike.extract</c> (Python: a dict). Page points, y down; y0 / y1 are the font's loose box.</summary>
public sealed class ShrikeWord
{
    /// <summary>The characters' text (each pdfium UTF-16 unit one character, as in Python; an unmapped 0 adds nothing).</summary>
    public required string Text { get; set; }
    public double X0 { get; set; }
    public double Y0 { get; set; }
    public double X1 { get; set; }
    public double Y1 { get; set; }
    /// <summary>Median loose box height, points.</summary>
    public double Size { get; set; }
    public (int R, int G, int B) Color { get; set; }
    /// <summary>Per character (x0, x1).</summary>
    public required List<(double X0, double X1)> Chars { get; set; }
    public int Line { get; set; }
    public bool Link { get; set; }
    /// <summary>Set by <c>_finish_page</c>.</summary>
    public bool Invisible { get; set; }
    /// <summary>Set only on the pieces of a split word (null: the key is absent).</summary>
    public bool? GlueLeft { get; set; }
    /// <summary>Set only on the pieces of a split word (null: the key is absent).</summary>
    public bool? GlueRight { get; set; }

    /// <summary><c>dict(w)</c>: a shallow copy.</summary>
    public ShrikeWord Clone() => (ShrikeWord)MemberwiseClone();
}

/// <summary>A candidate rule of <c>shrike.extract</c> (Python: a dict): a thin horizontal path or rect object.</summary>
public sealed class ShrikeRule
{
    public double X0 { get; set; }
    public double Y0 { get; set; }
    public double X1 { get; set; }
    public double Y1 { get; set; }
    public double Thick { get; set; }
    public (int R, int G, int B) Color { get; set; }
    /// <summary>"path" (stroked) or "rect".</summary>
    public required string Kind { get; set; }
    public int Dash { get; set; }

    /// <summary><c>dict(r)</c>.</summary>
    public ShrikeRule Clone() => (ShrikeRule)MemberwiseClone();
}

/// <summary><c>extract_page</c>'s result.</summary>
public sealed record ShrikePage(List<ShrikeWord> Words, List<ShrikeRule> Rules, (double W, double H) Wh, List<double[]> Images, int NVisibleChars);

/// <summary>
/// Python's <c>chars.shrike_raw</c> (<c>pdfpage._shrike_raw</c>): pdfium's per-character answers read by
/// <see cref="PdfPage.LoadPage"/>, the page's link rectangles and its stroke walk, so the marks pass need not open the
/// page again. Arrays are indexed by pdfium character (no surrogate joining).
/// </summary>
public sealed class ShrikeRaw
{
    public required double W { get; init; }
    public required double H { get; init; }
    public required uint[] Uni { get; init; }
    public required bool[] Tok { get; init; }
    /// <summary>FPDFText_GetCharBox: (left, right, bottom, top).</summary>
    public required double[][] Tb { get; init; }
    public required bool[] Lok { get; init; }
    /// <summary>FPDFText_GetLooseCharBox: (left, bottom, right, top).</summary>
    public required double[][] Lb { get; init; }
    public required int[] Gen { get; init; }
    public required bool[] FillOk { get; init; }
    public required int[] Fill { get; init; }
    public required List<double[]> Links { get; init; }
    public required List<ShrikeRule> Rules { get; init; }
    public required List<double[]> ExtraImages { get; init; }
    public required List<double[]> ExtraInvisible { get; init; }
}

/// <summary>
/// Port of <c>shrike/extract.py</c>: words and candidate rules from one PDF page (pypdfium2 only). Coordinates are page
/// points with y going down.
/// </summary>
public static class ShrikeExtract
{
    /// <summary><c>SPACE</c>.</summary>
    private static readonly HashSet<uint> Space = [0x20, 0x09, 0x0A, 0x0D, 0xA0, 0x3000];
    public const double MaxThick = 4.0;
    public const double MinLen = 2.0;
    public const double MinAspect = 3.0;
    /// <summary><c>_FORM_CAP</c> (MYNA_SHRIKE_FORMCAP default).</summary>
    public const int FormCap = 5000;
    /// <summary><c>LEADER_MIN</c>.</summary>
    public const int LeaderMin = 4;

    private sealed class Ch
    {
        public uint U;
        public required string C;
        public double X0, X1, Y0, Y1, Size;
        public (int, int, int) Color;
        public bool Gen;
    }

    private static (int, int, int, int)? Rgba(bool ok, uint r, uint g, uint b, uint a) => ok ? ((int)r, (int)g, (int)b, (int)a) : null;

    /// <summary><c>_links</c>: rectangles of link annotations (page points, y down).</summary>
    private static List<double[]> Links(IntPtr page, double H)
    {
        var out_ = new List<double[]>();
        int pos = 0;
        while (P.FPDFLink_Enumerate(page, ref pos, out IntPtr link) != 0)
        {
            if (P.FPDFLink_GetAnnotRect(link, out FsRectF r) != 0)
            {
                out_.Add([Math.Min((double)r.Left, r.Right), H - Math.Max((double)r.Top, r.Bottom),
                    Math.Max((double)r.Left, r.Right), H - Math.Min((double)r.Top, r.Bottom)]);
            }
        }

        return out_;
    }

    /// <summary><c>_weblinks</c>: rectangles of web links found in the text.</summary>
    private static List<double[]> WebLinks(IntPtr tp, double H)
    {
        var out_ = new List<double[]>();
        IntPtr wl = P.FPDFLink_LoadWebLinks(tp);
        if (wl == IntPtr.Zero) return out_;
        try
        {
            int n = P.FPDFLink_CountWebLinks(wl);
            for (int k = 0; k < n; k++)
            {
                int m = P.FPDFLink_CountRects(wl, k);
                for (int j = 0; j < m; j++)
                {
                    if (P.FPDFLink_GetRect(wl, k, j, out double l, out double t, out double r, out double b) != 0)
                        out_.Add([l, H - t, r, H - b]);
                }
            }
        }
        finally
        {
            P.FPDFLink_CloseWebLinks(wl);
        }

        return out_;
    }

    private static double PyMax(double a, double b) => b > a ? b : a;
    private static double PyMin(double a, double b) => b < a ? b : a;

    /// <summary><c>_walk</c>: thin horizontal path / rect objects as candidate rules; with <paramref name="images"/> /
    /// <paramref name="invisible"/> also image boxes and invisible text object boxes.</summary>
    internal static void Walk(IEnumerable<IntPtr> objs, double H, List<ShrikeRule> out_, int depth, List<double[]>? images, List<double[]>? invisible)
    {
        foreach (IntPtr o in objs)
        {
            int t = P.FPDFPageObj_GetType(o);
            if (t == P.FPDF_PAGEOBJ_FORM && depth < 6)
            {
                int n = P.FPDFFormObj_CountObjects(o);
                if (FormCap != 0 && n > FormCap) continue;
                var kids = new IntPtr[Math.Max(n, 0)];
                for (int k = 0; k < n; k++) kids[k] = P.FPDFFormObj_GetObject(o, (uint)k);
                Walk(kids, H, out_, depth + 1, images, invisible);
                continue;
            }

            if (t is not (P.FPDF_PAGEOBJ_PATH or P.FPDF_PAGEOBJ_IMAGE or P.FPDF_PAGEOBJ_TEXT)) continue;
            if (P.FPDFPageObj_GetBounds(o, out float lf, out float bf, out float rf, out float tf) == 0) continue;
            double l = lf, b = bf, r = rf, tp = tf;
            if (t != P.FPDF_PAGEOBJ_PATH)
            {
                if (images is not null && invisible is not null)
                {
                    double[] box = [l, H - tp, r, H - b];
                    if (t == P.FPDF_PAGEOBJ_IMAGE) images.Add(box);
                    else if (P.FPDFTextObj_GetTextRenderMode(o) == P.FPDF_TEXTRENDERMODE_INVISIBLE) invisible.Add(box);
                }

                continue;
            }

            double w = r - l, h = tp - b;
            int fillMode = 0, stroke = 0;
            P.FPDFPath_GetDrawMode(o, ref fillMode, ref stroke);
            float sw = 0;
            P.FPDFPageObj_GetStrokeWidth(o, ref sw);
            double thick = PyMax(h, stroke != 0 ? sw : 0.0);
            if (w < MinLen || thick > MaxThick || w < MinAspect * PyMax(thick, 0.1)) continue;
            (int, int, int, int)? col = null;
            if (stroke != 0)
            {
                bool ok = P.FPDFPageObj_GetStrokeColor(o, out uint cr, out uint cg, out uint cb, out uint ca) != 0;
                col = Rgba(ok, cr, cg, cb, ca);
            }

            if (col is null || col.Value.Item4 == 0)
            {
                bool ok = P.FPDFPageObj_GetFillColor(o, out uint cr, out uint cg, out uint cb, out uint ca) != 0;
                col = Rgba(ok, cr, cg, cb, ca);
            }

            if (col is not null && col.Value.Item4 == 0) continue;   // invisible
            (int R, int G, int B, int _) = col ?? (0, 0, 0, 255);
            double cy = H - (b + tp) / 2;
            int dash = stroke != 0 && P.FPDFPageObj_GetDashCount(o) > 0 ? 1 : 0;
            out_.Add(new ShrikeRule
            {
                X0 = l, X1 = r, Y0 = cy - thick / 2, Y1 = cy + thick / 2, Thick = thick, Color = (R, G, B),
                Kind = stroke != 0 ? "path" : "rect", Dash = dash,
            });
        }
    }

    private static IEnumerable<IntPtr> PageObjects(IntPtr page)
    {
        int n = P.FPDFPage_CountObjects(page);
        var a = new IntPtr[n];
        for (int k = 0; k < n; k++) a[k] = P.FPDFPage_GetObject(page, k);
        return a;
    }

    /// <summary><c>pdfpage._shrike_raw</c>: what extract_page reads per character, the page's links and its stroke walk,
    /// read on the page <see cref="PdfPage.LoadPage"/> already has open.</summary>
    internal static ShrikeRaw RawFromPage(IntPtr page, IntPtr tp, double pageW, double pageH, uint[] uni, bool[] tok, double[][] tb,
        bool[] lok, double[][] lb, int[] gen, bool[] fillok, int[] fill)
    {
        double H = pageH;
        List<double[]> links = Links(page, H);
        links.AddRange(WebLinks(tp, H));
        var rules = new List<ShrikeRule>();
        var images = new List<double[]>();
        var invisible = new List<double[]>();
        Walk(PageObjects(page), H, rules, 0, images, invisible);
        return new ShrikeRaw
        {
            W = pageW, H = H, Uni = uni, Tok = tok, Tb = tb, Lok = lok, Lb = lb, Gen = gen, FillOk = fillok, Fill = fill,
            Links = links, Rules = rules, ExtraImages = images, ExtraInvisible = invisible,
        };
    }

    private static string ChrOrEmpty(uint u) => u == 0 ? "" : u <= 0xFFFF ? ((char)u).ToString() : char.ConvertFromUtf32((int)u);

    /// <summary><c>chars_from_raw</c>: the chars list and link rectangles extract_page builds, from pdfium answers
    /// already read.</summary>
    private static List<Ch> CharsFromRaw(ShrikeRaw raw)
    {
        double H = raw.H;
        var chars = new List<Ch>(raw.Uni.Length);
        for (int i = 0; i < raw.Uni.Length; i++)
        {
            uint u = raw.Uni[i];
            (double l, double r) = raw.Tok[i] ? (raw.Tb[i][0], raw.Tb[i][1]) : (0.0, 0.0);
            double[] lb = raw.Lok[i] ? raw.Lb[i] : [0.0, 0.0, 0.0, 0.0];
            double bot = lb[1], top = lb[3];
            int f = raw.Fill[i];
            chars.Add(new Ch
            {
                U = u, C = ChrOrEmpty(u), X0 = l, X1 = r, Y0 = H - top, Y1 = H - bot, Size = PyMax(top - bot, 0.1),
                Color = raw.FillOk[i] ? ((f >> 16) & 255, (f >> 8) & 255, f & 255) : (0, 0, 0), Gen = raw.Gen[i] != 0,
            });
        }

        return chars;
    }

    /// <summary><c>extract(pdf_path, index)</c>: words, rules and the page size.</summary>
    public static (List<ShrikeWord> Words, List<ShrikeRule> Rules, (double W, double H) Wh) Extract(PdfDocument pdf, int index)
    {
        ShrikePage p = ExtractPage(pdf, index);
        return (p.Words, p.Rules, p.Wh);
    }

    /// <summary><c>extract_page(pdf_path, index, raw)</c> from answers <see cref="PdfPage.LoadPage"/> kept (raw with
    /// rules: nothing is read again).</summary>
    public static ShrikePage ExtractPage(ShrikeRaw raw) =>
        FinishPage(CharsFromRaw(raw), [.. raw.Links], [.. raw.Rules.Select(r => r)], [.. raw.ExtraImages], [.. raw.ExtraInvisible], raw.W, raw.H);

    /// <summary>
    /// <c>extract_page(pdf_path, index)</c>: <see cref="Extract"/> plus what the scan routing needs (image boxes, the count
    /// of visible characters). Python opens the file again for this; pass a document opened for the purpose
    /// (<see cref="PdfDocument.Open(string, string?, bool)"/> without a fresh library, as Python's second open).
    /// </summary>
    public static ShrikePage ExtractPage(PdfDocument pdf, int index)
    {
        using Pdf.PdfPage page = pdf.GetPage(index);
        lock (P.Lock)
        {
            double W = page.Width, H = page.Height;
            IntPtr tp = P.FPDFText_LoadPage(page.Handle);
            var chars = new List<Ch>();
            List<double[]> links;
            try
            {
                int n = P.FPDFText_CountChars(tp);
                for (int i = 0; i < n; i++)
                {
                    uint u = P.FPDFText_GetUnicode(tp, i);
                    double l = 0, r = 0, b = 0, t = 0;
                    P.FPDFText_GetCharBox(tp, i, ref l, ref r, ref b, ref t);
                    FsRectF lb = default;
                    P.FPDFText_GetLooseCharBox(tp, i, ref lb);
                    (int, int, int) color = P.FPDFText_GetFillColor(tp, i, out uint cr, out uint cg, out uint cb, out _) != 0
                        ? ((int)cr, (int)cg, (int)cb) : (0, 0, 0);
                    chars.Add(new Ch
                    {
                        U = u, C = ChrOrEmpty(u), X0 = l, X1 = r, Y0 = H - lb.Top, Y1 = H - lb.Bottom,
                        Size = PyMax((double)lb.Top - lb.Bottom, 0.1), Color = color, Gen = P.FPDFText_IsGenerated(tp, i) != 0,
                    });
                }

                links = Links(page.Handle, H);
                links.AddRange(WebLinks(tp, H));
            }
            finally
            {
                P.FPDFText_ClosePage(tp);
            }

            var rules = new List<ShrikeRule>();
            var images = new List<double[]>();
            var invisible = new List<double[]>();
            Walk(PageObjects(page.Handle), H, rules, 0, images, invisible);
            return FinishPage(chars, links, rules, images, invisible, W, H);
        }
    }

    private static ShrikePage FinishPage(List<Ch> chars, List<double[]> links, List<ShrikeRule> rules, List<double[]> images,
        List<double[]> inv, double W, double H)
    {
        List<ShrikeWord> words = Words(chars, links);
        int nVisible = 0;
        foreach (ShrikeWord w in words)
        {
            double cx = (w.X0 + w.X1) / 2, cy = (w.Y0 + w.Y1) / 2;
            w.Invisible = inv.Any(b => b[0] - 1 <= cx && cx <= b[2] + 1 && b[1] - 1 <= cy && cy <= b[3] + 1);
            if (!w.Invisible) nVisible += w.Text.Length;
        }

        rules = DropWhite(rules, words);
        rules = MergeSegments(rules);
        rules = DropLeaders(rules, words, W);
        words = SplitAtRuleEnds(words, rules);
        return new ShrikePage(words, rules, (W, H), images, nVisible);
    }

    private static int MinC((int R, int G, int B) c) => Math.Min(c.R, Math.Min(c.G, c.B));

    /// <summary><c>drop_white</c>: near-white lines are dropped, except under or through light text.</summary>
    public static List<ShrikeRule> DropWhite(List<ShrikeRule> rules, List<ShrikeWord> words)
    {
        var out_ = new List<ShrikeRule>();
        foreach (ShrikeRule r in rules)
        {
            if (MinC(r.Color) > 245)
            {
                double my = (r.Y0 + r.Y1) / 2;
                bool light = words.Any(w => MinC(w.Color) > 200 && w.X1 > r.X0 && w.X0 < r.X1 && w.Y0 - 2 <= my && my <= w.Y1 + 3);
                if (!light) continue;
            }

            out_.Add(r);
        }

        return out_;
    }

    /// <summary><c>merge_segments</c>: join collinear pieces of one line drawn end to end.</summary>
    public static List<ShrikeRule> MergeSegments(List<ShrikeRule> rules, double gap = 1.0)
    {
        if (rules.Count < 2) return rules;
        var groups = new Dictionary<(string, (int, int, int), double, double), List<ShrikeRule>>();
        var order = new List<(string, (int, int, int), double, double)>();
        foreach (ShrikeRule r in rules)
        {
            (string, (int, int, int), double, double) key = (r.Kind, r.Color, Py.Round(r.Thick, 1) + 0.0, Py.Round((r.Y0 + r.Y1) / 2 * 2) / 2.0 + 0.0);
            if (!groups.TryGetValue(key, out List<ShrikeRule>? g))
            {
                groups[key] = g = [];
                order.Add(key);
            }

            g.Add(r);
        }

        var out_ = new List<ShrikeRule>();
        foreach (var key in order)
        {
            List<ShrikeRule> g = [.. groups[key].OrderBy(r => r.X0)];
            ShrikeRule cur = g[0].Clone();
            foreach (ShrikeRule r in g.Skip(1))
            {
                if (r.X0 - cur.X1 <= gap && r.Dash == cur.Dash)
                {
                    cur.X1 = PyMax(cur.X1, r.X1);
                }
                else
                {
                    out_.Add(cur);
                    cur = r.Clone();
                }
            }

            out_.Add(cur);
        }

        return out_;
    }

    /// <summary><c>drop_leaders</c>: remove comment-balloon leader lines (groups of lines sharing one right end).</summary>
    public static List<ShrikeRule> DropLeaders(List<ShrikeRule> rules, IReadOnlyList<ShrikeWord> words, double? W = null, double tol = 1.0)
    {
        var cand = rules.Select((r, i) => (r, i)).Where(t => t.r.Dash != 0 || t.r.Kind == "path")
            .Select(t => (X1: t.r.X1, I: t.i)).OrderBy(t => t.X1).ThenBy(t => t.I).ToList();
        var drop = new HashSet<int>();
        int k = 0;
        while (k < cand.Count)
        {
            int j = k;
            while (j + 1 < cand.Count && cand[j + 1].X1 - cand[k].X1 <= tol) j++;
            var byCol = new Dictionary<((int, int, int)?, bool), List<int>>();
            var keys = new List<((int, int, int)?, bool)>();
            for (int t = k; t <= j; t++)
            {
                int i = cand[t].I;
                bool dash = rules[i].Dash != 0;
                var key = (dash ? ((int, int, int)?)null : rules[i].Color, dash);
                if (!byCol.TryGetValue(key, out List<int>? l))
                {
                    byCol[key] = l = [];
                    keys.Add(key);
                }

                l.Add(i);
            }

            foreach (var key in keys)
            {
                List<int> idx = byCol[key];
                if (idx.Count < LeaderMin) continue;
                if (!key.Item2)
                {
                    double end = cand[k].X1;
                    int starts = idx.Select(i => Py.Round(rules[i].X0 / 3)).Distinct().Count();
                    int pane = words.Count(w => w.X0 >= end + 3);
                    if (starts < 0.75 * idx.Count || W is null || end < 0.55 * W || pane < 3) continue;
                }

                drop.UnionWith(idx);
            }

            k = j + 1;
        }

        return drop.Count > 0 ? [.. rules.Where((_, i) => !drop.Contains(i))] : rules;
    }

    /// <summary><c>split_at_rule_ends</c>: split a word where one mark ends and a different one begins inside it.</summary>
    public static List<ShrikeWord> SplitAtRuleEnds(List<ShrikeWord> words, List<ShrikeRule> rules)
    {
        var out_ = new List<ShrikeWord>();
        foreach (ShrikeWord w in words)
        {
            List<(double X0, double X1)> ch = w.Chars;
            if (ch.Count < 4 || ch.Count != w.Text.Length)
            {
                out_.Add(w);
                continue;
            }

            double h = w.Y1 - w.Y0;
            List<ShrikeRule> near = rules.Where(r => w.Y0 + 0.25 * h <= (r.Y0 + r.Y1) / 2 && (r.Y0 + r.Y1) / 2 <= w.Y1 + 0.45 * h
                                                     && r.X1 > ch[0].X0 && r.X0 < ch[^1].X1).ToList();

            double Cov(ShrikeRule r, int a, int b) =>
                Math.Max(0.0, PyMin(r.X1, ch[b - 1].X1) - PyMax(r.X0, ch[a].X0)) / PyMax(ch[b - 1].X1 - ch[a].X0, 0.1);

            var cuts = new SortedSet<int>();
            foreach (ShrikeRule r in near)
            {
                foreach (double edge in (ReadOnlySpan<double>)[r.X0, r.X1])
                {
                    for (int i = 2; i < ch.Count - 1; i++)
                    {
                        double cw = PyMax(ch[i].X1 - ch[i].X0, 0.5);
                        if (!(ch[i - 1].X1 - 0.3 * cw <= edge && edge <= ch[i].X0 + 0.3 * cw)) continue;
                        double left = Cov(r, 0, i), right = Cov(r, i, ch.Count);
                        (int A, int B) bare;
                        if (left >= 0.8 && right <= 0.2) bare = (i, ch.Count);
                        else if (right >= 0.8 && left <= 0.2) bare = (0, i);
                        else continue;
                        double ry = (r.Y0 + r.Y1) / 2;
                        List<ShrikeRule> level = near.Where(o => !ReferenceEquals(o, r) && Math.Abs((o.Y0 + o.Y1) / 2 - ry) <= 0.15 * h).ToList();
                        if (level.Any(o => Cov(o, bare.A, bare.B) > 0.2)) continue;
                        if (near.Any(o => !ReferenceEquals(o, r) && !level.Contains(o) && Cov(o, bare.A, bare.B) >= 0.8)) cuts.Add(i);
                    }
                }
            }

            if (cuts.Count == 0)
            {
                out_.Add(w);
                continue;
            }

            List<int> bounds = [0, .. cuts, ch.Count];
            for (int k = 0; k < bounds.Count - 1; k++)
            {
                int a = bounds[k], b = bounds[k + 1];
                ShrikeWord p = w.Clone();
                p.Text = w.Text[a..b];
                p.Chars = ch.GetRange(a, b - a);
                p.X0 = ch[a].X0;
                p.X1 = ch[b - 1].X1;
                p.GlueLeft = k > 0 || (w.GlueLeft ?? false);
                p.GlueRight = k < bounds.Count - 2 || (w.GlueRight ?? false);
                out_.Add(p);
            }
        }

        return out_;
    }

    /// <summary><c>_words</c>: consecutive characters split at spaces, line breaks, vertical jumps, backward jumps and
    /// forward gaps.</summary>
    private static List<ShrikeWord> Words(List<Ch> chars, List<double[]> links)
    {
        var words = new List<ShrikeWord>();
        var cur = new List<Ch>();
        int lineId = 0;

        void Flush()
        {
            if (cur.Count == 0) return;
            double x0 = cur.Min(c => c.X0), x1 = cur.Max(c => c.X1), y0 = cur.Min(c => c.Y0), y1 = cur.Max(c => c.Y1);
            double size = cur.Select(c => c.Size).Order().ElementAt(cur.Count / 2);
            (int, int, int) col = cur[cur.Count / 2].Color;
            double cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
            bool link = links.Any(a => a[0] - 1 <= cx && cx <= a[2] + 1 && a[1] - 1 <= cy && cy <= a[3] + 1);
            words.Add(new ShrikeWord
            {
                Text = string.Concat(cur.Select(c => c.C)), X0 = x0, Y0 = y0, X1 = x1, Y1 = y1, Size = size, Color = col,
                Chars = [.. cur.Select(c => (c.X0, c.X1))], Line = lineId, Link = link,
            });
            cur.Clear();
        }

        Ch? prev = null;
        foreach (Ch ch in chars)
        {
            if (ch.U is 0x0A or 0x0D || (ch.Gen && ch.U is 0x0A or 0x0D or 0x20))
            {
                Flush();
                if (ch.U is 0x0A or 0x0D) lineId++;
                prev = null;
                continue;
            }

            if (Space.Contains(ch.U) || ch.X1 <= ch.X0)
            {
                Flush();
                prev = null;
                continue;
            }

            if (prev is not null)
            {
                double gap = ch.X0 - prev.X1;
                bool jump = Math.Abs((ch.Y0 + ch.Y1) / 2 - (prev.Y0 + prev.Y1) / 2) > 0.6 * PyMax(prev.Y1 - prev.Y0, 1);
                if (jump || gap < -0.6 * PyMax(prev.Size, 1))
                {
                    Flush();
                    lineId++;
                }
                else if (gap > 0.3 * PyMax(prev.Size, 1))
                {
                    Flush();
                }
            }

            cur.Add(ch);
            prev = ch;
        }

        Flush();
        return words;
    }
}
