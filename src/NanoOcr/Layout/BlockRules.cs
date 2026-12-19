using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using NanoOcr.Core;

namespace NanoOcr;

/// <summary>
/// Port of <c>pipeline.py</c>'s module-level block and table helpers that work on segments, blocks and table HTML only
/// (label fixes, table checks, table merges). Each method is named after its Python function. Options are their
/// defaults (<c>MYNA_EDGE_HEADINGS=1</c>, <c>MYNA_EDGE_LOCK=furn</c>, <c>MYNA_PAGENUM=1</c>, <c>MYNA_FURNWIDE=1</c>,
/// <c>MYNA_SALUTE=1</c>, <c>MYNA_SCANMATH_DISPLAY=1</c>, <c>MYNA_HEAD_SHORT=0</c>, <c>MYNA_HWTEXT=0</c>,
/// <c>MYNA_TAB_ROWSEG_MIN=2</c>); a rule that is off by default (<see cref="SparseTable"/>, <see cref="StackTables"/>,
/// <see cref="HandBlocks"/>) is ported and left to the caller to apply.
/// <para>Python marks blocks with an ad-hoc <c>lock</c> attribute (furniture found by pattern that later rules must not
/// relabel); <see cref="IsLocked"/> / <see cref="Lock"/> keep it beside the block. A new <see cref="Block"/> starts unlocked,
/// as a new Python Block does.</para>
/// </summary>
public static partial class BlockRules
{
    public const double HeadSz = 1.4, FurnHead = 1.5, HeadOcr = 1.4, FurnOcr = 1.5;
    public const int HeadShort = 5;
    public const int TabRowsegMin = 2;
    public const double EdgeTop = 0.08, EdgeBottom = 0.06;
    public const int EdgeLines = 3, EdgeWords = 25;
    public const double EdgeOuterTop = 0.05, EdgeOuterBottom = 0.04;
    public const int EdgeOuterWords = 6;
    public const double PagenumTop = 0.10, PagenumBottom = 0.15;
    public const double FurnwideTop = 0.10, FurnwideBottom = 0.12;
    public const int HwtextWords = 4;
    private const string EdgeLock = "furn";
    private const bool EdgeHeadings = true;
    private static readonly bool HeadShortOn = false;   // MYNA_HEAD_SHORT

    private static readonly ConditionalWeakTable<Block, object> Locks = [];

    /// <summary><c>getattr(bl, "lock", False)</c>.</summary>
    public static bool IsLocked(Block b) => Locks.TryGetValue(b, out _);

    /// <summary><c>bl.lock = True</c>.</summary>
    public static void Lock(Block b) => Locks.AddOrUpdate(b, true);

    private const RegexOptions O = RegexOptions.CultureInvariant;
    private const RegexOptions OI = RegexOptions.CultureInvariant | RegexOptions.IgnoreCase;

    [GeneratedRegex(@"^\s*([•·▪●○■□◆◇►▶➢➤✓✔\-–—*»«&e]|\(?\d{1,2}[.)、．]|\(\d{1,2}\)|[①-⑳]|[A-Ha-h][.)、．]|\([A-Ha-h]\)|[一二三四五六七八九十]+[、.．])\s*$", O)]
    private static partial Regex MarkRe();

    [GeneratedRegex(@"<tr[^>]*>(.*?)</tr>", O | RegexOptions.Singleline)]
    private static partial Regex RowAnyRe();

    [GeneratedRegex(@"<tr>(.*?)</tr>", O | RegexOptions.Singleline)]
    private static partial Regex TrRe();

    [GeneratedRegex(@"<t[dh][^>]*>(.*?)</t[dh]>", O | RegexOptions.Singleline)]
    private static partial Regex CellBodyRe();

    [GeneratedRegex(@"<t[dh]([^>]*)>(.*?)</t[dh]>", O | RegexOptions.Singleline)]
    private static partial Regex CellAttrBodyRe();

    [GeneratedRegex(@"<t[dh]([^>]*)>", O)]
    private static partial Regex CellRe();

    [GeneratedRegex(@"colspan=""(\d+)""", O)]
    private static partial Regex ColspanRe();

    [GeneratedRegex(@"<[^>]+>", O)]
    private static partial Regex TagRe();

    private const string B = Np.B;

    [GeneratedRegex(@"^\s*(page|p\.|pp\.|seite|página)?\s*[\divxlc]{1,4}(\s*(/|of|de|von)\s*\d{1,4})?\s*$|https?://|www\.|" + B + "doi" + B + "|" + B + "issn" + B + "|"
        + B + @"vol\.?\s*\d|" + B + @"no\.\s*\d|©|" + B + "copyright" + B + "|" + B + @"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}" + B + "|"
        + B + @"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+(19|20)\d\d" + B, OI)]
    private static partial Regex FurnRe();

    [GeneratedRegex(@"^\s*(page|p\.|seite|página|стр\.?|[-–—])?\s*([\d]{1,4}|[ivxlc]{1,6})\s*[-–—]?\s*$", OI)]
    private static partial Regex PagenumRe();

    [GeneratedRegex(B + @"(том|№|nº|n°|vol\.?|no\.?)\s*\d|please cite this article|contents lists available|is a service provided by|"
        + @"downloaded from|all rights reserved|" + B + "published online" + B + "|" + B + @"journal of" + B + @".*\d{4}", OI)]
    private static partial Regex Furn2Re();

    [GeneratedRegex(@"^\s*(dear" + B + "|best regards|kind regards|warm regards|regards,|yours" + B + "|sincerely|respectfully|for and on behalf|"
        + @"with (best|kind|warm) (regards|wishes)|thank you,|thanks,|cordially)", OI)]
    private static partial Regex SaluteRe();

    [GeneratedRegex(@"^(\(\s*(\d+[a-z]?(\.\d+)*\.?|[A-Za-z]|[IVXivx]+|[A-Z]?\d+(\.\d+)*)\s*\)|\[\s*\d+(\.\d+)*\s*\]|\d+(\.\d+)*\.)$", O)]
    internal static partial Regex EqLabelRe();

    [GeneratedRegex(@"^\s*(table|tab\.|tbl\.|figure|fig\.|source|note|notes|\*|表|图|圖)", OI)]
    private static partial Regex CaptionStartRe();

    private static string CellText(string c) => PyUnicode.Strip(Np.HtmlUnescape(TagRe().Replace(c, " ")));

    // ------------------------------------------------------------------ table HTML checks

    /// <summary>
    /// <c>_list_table</c>: a table read from a bullet / numbered list, an outline or an exercise list: at most 3 columns,
    /// list markers in the first column of >= 70% of its rows, prose (>= 20 characters on average) in the last.
    /// </summary>
    public static bool ListTable(string html)
    {
        List<List<string>> cells = [.. RowAnyRe().Matches(html)
            .Select(r => CellBodyRe().Matches(r.Groups[1].Value).Select(c => CellText(c.Groups[1].Value)).ToList())
            .Where(c => c.Any(x => x.Length > 0))];
        if (cells.Count == 0 || cells.Max(c => c.Count) > 3) return false;
        List<string> first = [.. cells.Where(c => c.Count >= 2 && c[0].Length > 0).Select(c => c[0])];
        if (first.Count == 0) return false;
        int mark = first.Count(x => MarkRe().IsMatch(x));
        List<string> last = [.. cells.Where(c => c.Count >= 2).Select(c => c[^1])];
        double prose = last.Sum(Np.Len) / (double)Math.Max(1, last.Count);
        return mark >= 0.7 * first.Count && prose >= 20;
    }

    /// <summary>
    /// <c>_grid_regions</c>: connected sets of crossing horizontal / vertical rules with >= min_h / min_v rules and >=
    /// min_x crossings: [(x0, y0, x1, y1)] page px.
    /// </summary>
    public static List<(double X0, double Y0, double X1, double Y1)> GridRegions(float[][] hr, float[][] vr, double unit, int minH = 3,
        int minV = 3, int minX = 6)
    {
        int nh = hr.Length, nv = vr.Length;
        var o = new List<(double, double, double, double)>();
        if (nh < minH || nv < minV) return o;
        float tol = (float)Math.Max(0.6 * unit, 3.0);
        var cross = new bool[nh, nv];
        for (int i = 0; i < nh; i++)
        {
            float hy = (hr[i][1] + hr[i][3]) / 2;
            for (int j = 0; j < nv; j++)
            {
                float vx = (vr[j][0] + vr[j][2]) / 2;
                cross[i, j] = vx >= hr[i][0] - tol && vx <= hr[i][2] + tol && hy >= vr[j][1] - tol && hy <= vr[j][3] + tol;
            }
        }

        int[] par = [.. Enumerable.Range(0, nh + nv)];

        int F(int a)
        {
            while (par[a] != a)
            {
                par[a] = par[par[a]];
                a = par[a];
            }

            return a;
        }

        for (int i = 0; i < nh; i++)
            for (int j = 0; j < nv; j++)
                if (cross[i, j]) par[F(i)] = F(nh + j);
        var comp = new Dictionary<int, List<int>>();
        var keys = new List<int>();
        for (int k = 0; k < nh + nv; k++)
        {
            int r = F(k);
            if (!comp.TryGetValue(r, out var l))
            {
                comp[r] = l = [];
                keys.Add(r);
            }

            l.Add(k);
        }

        foreach (int key in keys)
        {
            List<int> ks = comp[key];
            List<int> hi = [.. ks.Where(k => k < nh)], vi = [.. ks.Where(k => k >= nh).Select(k => k - nh)];
            if (hi.Count < minH || vi.Count < minV) continue;
            int nx = 0;
            foreach (int i in hi)
                foreach (int j in vi)
                    if (cross[i, j]) nx++;
            if (nx < minX) continue;
            List<float[]> R = [.. hi.Select(i => hr[i]), .. vi.Select(j => vr[j])];
            o.Add((R.Min(r => r[0]), R.Min(r => r[1]), R.Max(r => r[2]), R.Max(r => r[3])));
        }

        return o;
    }

    /// <summary><c>_sparse_table</c>: a "table" with fewer than two columns holding text in >= 25% of its rows.</summary>
    public static bool SparseTable(string html)
    {
        var grid = new List<List<string>>();
        foreach (Match r in RowAnyRe().Matches(html))
        {
            var row = new List<string>();
            foreach (Match c in CellAttrBodyRe().Matches(r.Groups[1].Value))
            {
                Match m = ColspanRe().Match(c.Groups[1].Value);
                row.Add(CellText(c.Groups[2].Value));
                for (int k = 1; k < (m.Success ? int.Parse(m.Groups[1].Value) : 1); k++) row.Add("");
            }

            if (row.Any(x => x.Length > 0)) grid.Add(row);
        }

        if (grid.Count < 2) return false;
        int ncol = grid.Max(r => r.Count);
        int dense = Enumerable.Range(0, ncol).Count(j => grid.Count(r => j < r.Count && r[j].Length > 0) >= 0.25 * grid.Count);
        return dense < 2;
    }

    /// <summary><c>_table_columns</c>: the widest row of a table's HTML, in grid columns (colspans counted).</summary>
    public static int TableColumns(string html)
    {
        int best = 0;
        foreach (Match tr in TrRe().Matches(html))
        {
            int n = 0;
            foreach (Match c in CellRe().Matches(tr.Groups[1].Value))
            {
                Match m = ColspanRe().Match(c.Groups[1].Value);
                n += m.Success ? int.Parse(m.Groups[1].Value) : 1;
            }

            best = Math.Max(best, n);
        }

        return best;
    }

    // ------------------------------------------------------------------ table blocks

    /// <summary>
    /// <c>_stack_tables</c> (off by default, <c>MYNA_TAB_STACK</c>): table blocks directly on top of each other (x extents
    /// overlapping >= 60 % of the narrower, gap &lt;= 2.5 median line heights, no other block between) are one table.
    /// </summary>
    public static List<Block> StackTables(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        List<Block> tabs = [.. blocks.Where(b => b.Label == "table").OrderBy(b => (double)b.Box[1])];
        if (tabs.Count < 2) return blocks;
        List<Block> others = [.. blocks.Where(b => b.Label != "table")];
        List<double> hs = [.. tabs.SelectMany(b => b.Segs).Select(i => (double)(segs[i].Box[3] - segs[i].Box[1]))];
        double lh = hs.Count > 0 ? Np.Median(hs) : 10.0;
        var merged = new List<Block> { tabs[0] };
        foreach (Block b in tabs.Skip(1))
        {
            Block a = merged[^1];
            double ax0 = a.Box[0], ay0 = a.Box[1], ax1 = a.Box[2], ay1 = a.Box[3];
            double bx0 = b.Box[0], by0 = b.Box[1], bx1 = b.Box[2], by1 = b.Box[3];
            double ov = Math.Min(ax1, bx1) - Math.Max(ax0, bx0);
            double gap = by0 - ay1;
            bool between = others.Any(o => o.Box[1] < by0 && o.Box[3] > ay1
                && Math.Min(o.Box[2], Math.Max(ax1, bx1)) > Math.Max(o.Box[0], Math.Min(ax0, bx0)));
            if (ov >= 0.6 * Math.Min(ax1 - ax0, bx1 - bx0) && gap <= 2.5 * lh && !between)
                merged[^1] = new Block("table", [.. a.Segs, .. b.Segs],
                    Box.Of(Math.Min(ax0, bx0), Math.Min(ay0, by0), Math.Max(ax1, bx1), Math.Max(ay1, by1)));
            else
                merged.Add(b);
        }

        return merged.Count == tabs.Count ? blocks : [.. others, .. merged];
    }

    /// <summary><c>_one_line_rows</c>: the block's segments form >= TAB_ROWSEG_MIN rows and no row holds two segments side
    /// by side.</summary>
    public static bool OneLineRows(IReadOnlyList<Seg> segs, IReadOnlyList<int> ids)
    {
        var rows = new List<double[]>();
        foreach (float[] b in ids.Select(i => segs[i].Box).OrderBy(b => (b[1] + b[3]) / 2))
        {
            double h = Math.Max((double)(b[3] - b[1]), 1.0);
            bool hit = false;
            foreach (double[] r in rows)
            {
                double ov = Math.Min(b[3], r[1]) - Math.Max(b[1], r[0]);
                if (ov > 0.5 * Math.Min(h, r[1] - r[0]))
                {
                    r[2]++;
                    r[0] = Math.Min(r[0], b[1]);
                    r[1] = Math.Max(r[1], b[3]);
                    hit = true;
                    break;
                }
            }

            if (!hit) rows.Add([b[1], b[3], 1]);
        }

        return rows.Count >= TabRowsegMin && rows.All(r => r[2] == 1);
    }

    /// <summary><c>_one_line</c>: the segments' centres lie within 0.6 x their median height.</summary>
    public static bool OneLine(IReadOnlyList<Seg> segs, IReadOnlyList<int> ids)
    {
        float[] cy = [.. ids.Select(i => (segs[i].Box[1] + segs[i].Box[3]) / 2)];
        return cy.Max() - cy.Min() < (float)(0.6 * MedianHeight(segs, ids));
    }

    /// <summary>
    /// <c>float(_fmedian([max(segs[i].box[3] - segs[i].box[1], 1.0) for i in ids]))</c>: Python's max keeps the float32
    /// height (a float32 median) unless some height is below 1 (then the list mixes types: a float64 median).
    /// </summary>
    private static double MedianHeight(IReadOnlyList<Seg> segs, IReadOnlyList<int> ids)
    {
        float[] hs = [.. ids.Select(i => segs[i].Box[3] - segs[i].Box[1])];
        if (hs.All(h => h >= 1.0f)) return FastNp.Median(hs);
        return Np.Median([.. hs.Select(h => h >= 1.0f ? (double)h : 1.0)]);
    }

    /// <summary>
    /// <c>_glue_table_heads</c>: a table's header row read as a block of its own directly above it joins the table (a
    /// one-line table at least half the table's width, or a short one-line text / heading over some of its columns).
    /// </summary>
    public static List<Block> GlueTableHeads(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        bool changed = true;
        while (changed)
        {
            changed = false;
            foreach (Block T in blocks.Where(b => b.Label == "table").ToList())
            {
                double tx0 = T.Box[0], ty0 = T.Box[1], tx1 = T.Box[2];
                double tw = Math.Max(tx1 - tx0, 1.0);
                foreach (Block Bk in blocks)
                {
                    if (ReferenceEquals(Bk, T) || Bk.Label is not ("table" or "text" or "heading") || Bk.Segs.Count == 0) continue;
                    double bx0 = Bk.Box[0], bx1 = Bk.Box[2], by1 = Bk.Box[3];
                    double h = MedianHeight(segs, Bk.Segs);
                    double gap = ty0 - by1;
                    if (!(-0.3 * h <= gap && gap <= (Bk.Label == "table" ? 2.5 : 1.5) * h) || bx0 < tx0 - 0.02 * tw || bx1 > tx1 + 0.02 * tw)
                        continue;
                    if (!OneLine(segs, Bk.Segs)) continue;
                    string txt = PyUnicode.Strip(string.Join(" ", Bk.Segs.Select(i => segs[i].Text)));
                    bool ok = Bk.Label == "table"
                        ? bx1 - bx0 >= 0.5 * tw
                        : PyUnicode.Split(txt).Length <= 8 && !CaptionStartRe().IsMatch(txt) && bx0 > tx0 + 0.08 * tw
                          && Math.Abs((bx0 + bx1) / 2 - (tx0 + tx1) / 2) > 0.10 * tw;
                    if (ok)
                    {
                        T.Segs = [.. Bk.Segs, .. T.Segs];
                        T.Box = Box.Union([T.Box, Bk.Box]);
                        blocks = [.. blocks.Where(b => !ReferenceEquals(b, Bk))];
                        changed = true;
                        break;
                    }
                }

                if (changed) break;
            }
        }

        return blocks;
    }

    /// <summary>
    /// <c>_demote_bullet_tables</c>: a two-column 'table' whose first column holds only bullet marks and whose second
    /// column is running text (>= 25 characters per row on average) is a bulleted list: its block becomes text.
    /// </summary>
    public static void DemoteBulletTables(List<Block> blocks)
    {
        foreach (Block bl in blocks)
        {
            if (bl.Label != "table" || string.IsNullOrEmpty(bl.Html)) continue;
            List<string> rows = [.. TrRe().Matches(bl.Html).Select(m => m.Groups[1].Value)];
            if (rows.Count < 2) continue;
            List<List<string>> cells = [.. rows.Select(r => CellBodyRe().Matches(r).Select(x => PyUnicode.Strip(TagRe().Replace(x.Groups[1].Value, " "))).ToList())];
            if (cells.Any(c => c.Count != 2)) continue;
            List<string> first = [.. cells.Select(c => c[0])], second = [.. cells.Select(c => c[1])];
            if (first.All(f => Np.Len(f) <= 2 && !Np.Cps(f).Any(PyUnicode.IsDigit)) && second.Sum(Np.Len) / (double)second.Count >= 25)
            {
                bl.Label = "text";
                bl.Html = null;
            }
        }
    }

    /// <summary>
    /// <c>_merge_tables</c>: <paramref name="blocks"/> (reading order) with the table blocks of the alternative layout
    /// <paramref name="alt"/> put in: each table takes its segments out of the blocks that held them and stands where the
    /// first of them stood.
    /// </summary>
    public static List<Block> MergeTables(List<Block> blocks, IReadOnlyList<Block> alt, IReadOnlyList<Seg> segs)
    {
        List<Block> tabs = [.. alt.Where(b => b.Label == "table")];
        if (tabs.Count == 0) return blocks;
        var taken = tabs.SelectMany(t => t.Segs).ToHashSet();
        var o = new List<Block>();
        var placed = new HashSet<int>();
        foreach (Block bl in blocks)
        {
            for (int k = 0; k < tabs.Count; k++)
                if (!placed.Contains(k) && bl.Segs.Any(si => taken.Contains(si) && tabs[k].Segs.Contains(si)))
                {
                    o.Add(tabs[k]);
                    placed.Add(k);
                }

            List<int> rest = [.. bl.Segs.Where(si => !taken.Contains(si))];
            if (rest.Count > 0) o.Add(new Block(bl.Label, rest, Box.Union(rest.Select(si => segs[si].Box)), bl.Html));
        }

        for (int k = 0; k < tabs.Count; k++)
            if (!placed.Contains(k)) o.Add(tabs[k]);
        return o;
    }

    // ------------------------------------------------------------------ label fixes

    /// <summary>
    /// <c>_relabel</c>: fix block labels from type cues the layout net misses. <paramref name="charSizes"/>: the text
    /// layer's per-character font sizes (<c>layer.chars.size</c>), or null on scans (Python: <c>layer is None</c>).
    /// </summary>
    public static void Relabel(List<Block> blocks, IReadOnlyList<Seg> segs, float[]? charSizes, int H)
    {
        Func<Block, bool> szOk = _ => false;
        if (charSizes is not null)
        {
            double body0 = SizeMedian(charSizes, segs, Enumerable.Range(0, segs.Count));
            szOk = bl => body0 > 0 && SizeMedian(charSizes, segs, bl.Segs) is var v && 0 < v && v <= 1.15 * body0;
        }

        EdgeFurniture(blocks, segs, H, szOk);
        PageNumbers(blocks, segs, H);
        WideFurniture(blocks, segs, H);
        if (charSizes is not null)
        {
            double body = SizeMedian(charSizes, segs, Enumerable.Range(0, segs.Count));
            LayerHeadings(blocks, segs, charSizes, body);
            ListHeadings(blocks, segs);
            DisplayFurniture(blocks, segs, charSizes, body);
        }
        else
        {
            DisplayBlocks(blocks, segs);
            WordEquations(blocks, segs);
            ListHeadings(blocks, segs);
            ScanHeadings(blocks, segs);
        }

        Salutations(blocks, segs);   // last: the size / short-line heading rules above must not make a salutation a heading again
    }

    /// <summary>
    /// <c>_hand_blocks</c> (off by default, <c>MYNA_HWTEXT</c>): a heading / footnote / page_furniture block whose lines
    /// the handwriting reader mostly read, with >= 2 lines or >= HWTEXT_WORDS words, is handwritten body text.
    /// </summary>
    public static void HandBlocks(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        foreach (Block bl in blocks)
        {
            if (bl.Label is not ("heading" or "footnote" or "page_furniture") || bl.Segs.Count == 0 || IsLocked(bl)) continue;
            List<Seg> ss = [.. bl.Segs.Select(i => segs[i])];
            if (ss.Count(x => x.Hw) * 2 < ss.Count) continue;
            if (ss.Select(x => x.Line).Distinct().Count() >= 2 || PyUnicode.Split(BlockText(segs, bl)).Length >= HwtextWords) bl.Label = "text";
        }
    }

    /// <summary><c>_salutations</c>: a letter's salutation or closing is text, not a heading.</summary>
    public static void Salutations(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        foreach (Block bl in blocks)
            if (bl.Label == "heading" && bl.Segs.Count > 0 && SaluteRe().IsMatch(BlockText(segs, bl))) bl.Label = "text";
    }

    private static int LineCount(IReadOnlyList<Seg> segs, Block bl) => bl.Segs.Select(si => segs[si].Line).Distinct().Count();

    /// <summary>
    /// <c>_page_numbers</c>: a one-line text / heading block that is only a page number, in the top PAGENUM_TOP or bottom
    /// PAGENUM_BOTTOM of the page with no other block between it and that edge, is page furniture.
    /// </summary>
    public static void PageNumbers(List<Block> blocks, IReadOnlyList<Seg> segs, int H)
    {
        float bottom = (float)((1.0 - PagenumBottom) * H), top = (float)(PagenumTop * H);
        foreach (Block bl in blocks)
        {
            if (bl.Label is not ("text" or "heading" or "page_furniture") || bl.Segs.Count == 0 || IsLocked(bl)) continue;
            if (LineCount(segs, bl) != 1 || !PagenumRe().IsMatch(BlockText(segs, bl))) continue;
            List<Block> others = [.. blocks.Where(b => !ReferenceEquals(b, bl) && b.Segs.Count > 0 && b.Label != "page_furniture")];
            if (bl.Box[1] >= bottom && !others.Any(b => b.Box[1] >= bl.Box[3] - 2))
            {
                bl.Label = "page_furniture";
                Lock(bl);
            }
            else if (bl.Box[3] <= top && !others.Any(b => b.Box[3] <= bl.Box[1] + 2))
            {
                bl.Label = "page_furniture";
                Lock(bl);
            }
        }
    }

    /// <summary>
    /// <c>_wide_furniture</c>: a short block (&lt;= 2 lines, &lt;= 25 words) that reads like page furniture in the top
    /// FURNWIDE_TOP or bottom FURNWIDE_BOTTOM, with only furniture between it and that edge, is furniture.
    /// </summary>
    public static void WideFurniture(List<Block> blocks, IReadOnlyList<Seg> segs, int H)
    {
        float bottom = (float)((1.0 - FurnwideBottom) * H), top = (float)(FurnwideTop * H);
        foreach (Block bl in blocks)
        {
            if (bl.Label is not ("text" or "heading" or "footnote" or "caption") || bl.Segs.Count == 0 || IsLocked(bl)) continue;
            string txt = BlockText(segs, bl);
            if (LineCount(segs, bl) > 2 || PyUnicode.Split(txt).Length > 25 || !(FurnRe().IsMatch(txt) || Furn2Re().IsMatch(txt))) continue;
            List<Block> others = [.. blocks.Where(b => !ReferenceEquals(b, bl) && b.Segs.Count > 0 && b.Label != "page_furniture")];
            if (bl.Box[1] >= bottom && !others.Any(b => b.Box[1] >= bl.Box[3] - 2))
            {
                bl.Label = "page_furniture";
                Lock(bl);
            }
            else if (bl.Box[3] <= top && !others.Any(b => b.Box[3] <= bl.Box[1] + 2))
            {
                bl.Label = "page_furniture";
                Lock(bl);
            }
        }
    }

    /// <summary>
    /// <c>_edge_furniture</c>: a short text block (at most EDGE_LINES lines and EDGE_WORDS words) lying wholly in the top
    /// EDGE_TOP or bottom EDGE_BOTTOM of the page is a running head, letterhead or footer, when the page has body text
    /// between. <paramref name="szOk"/>: a block set no larger than the body text (text layer only).
    /// </summary>
    public static void EdgeFurniture(List<Block> blocks, IReadOnlyList<Seg> segs, int H, Func<Block, bool>? szOk = null)
    {
        szOk ??= _ => false;
        float top = (float)(EdgeTop * H), bottom = (float)((1.0 - EdgeBottom) * H);
        bool Inside(Block bl) => bl.Box[3] > top && bl.Box[1] < bottom;   // EDGE_LOCK != "0"
        string[] body = ["text", "list", "table", "figure", "caption", "heading", "footnote", "equation"];
        if (!blocks.Any(bl => body.Contains(bl.Label) && Inside(bl))) return;   // body between (a page-long table / a figure page too)
        foreach (Block bl in blocks)
        {
            if (bl.Segs.Count == 0 || !(bl.Box[3] <= top || bl.Box[1] >= bottom)) continue;
            string txt = BlockText(segs, bl);
            int nl = LineCount(segs, bl);
            bool furn = EdgeLock != "0" && FurnRe().IsMatch(txt);
            // (the outer-band rule, EDGE_LOCK == "band", is off)
            if (bl.Label == "page_furniture")
            {
                // the layout model's own page header / footer: kept when it reads as one
                if (furn) Lock(bl);
                continue;
            }

            int nw = PyUnicode.Split(txt).Length;
            if (bl.Label is "footnote" or "caption" && furn && nl <= EdgeLines && nw <= EdgeWords)
            {
                bl.Label = "page_furniture";   // journal / URL lines at the edge the layout took for notes
                Lock(bl);
                continue;
            }

            if (bl.Label is not ("text" or "heading")) continue;
            if (bl.Label == "heading")
            {
                // a heading in the band is furniture only when it reads like it or is one short line no larger than the
                // body text (szOk, text layer only): page-top titles stay headings
                if (!EdgeHeadings || !(FurnRe().IsMatch(txt) || (nl == 1 && nw <= 8 && szOk(bl)))) continue;
            }

            if (nl <= EdgeLines && nw <= EdgeWords)
            {
                bl.Label = "page_furniture";
                if (furn) Lock(bl);
            }
        }
    }

    /// <summary><c>_size_median</c>: median text-layer font size of the characters of segments ids (0 when they have
    /// none).</summary>
    public static double SizeMedian(float[] sz, IReadOnlyList<Seg> segs, IEnumerable<int> ids)
    {
        var v = new List<double>();
        foreach (int si in ids)
            foreach (List<int> wc in segs[si].Chars)
                foreach (int c in wc)
                    if (c < sz.Length) v.Add(sz[c >= 0 ? c : sz.Length + c]);
        return v.Count > 0 ? Np.Median(v) : 0.0;
    }

    /// <summary><c>_block_text</c>.</summary>
    public static string BlockText(IReadOnlyList<Seg> segs, Block bl) => PyUnicode.Strip(string.Join(" ", bl.Segs.Select(si => segs[si].Text)));

    /// <summary>
    /// <c>_layer_headings</c>: text layer: a "heading" that starts lower case or ends in a comma / semicolon is text; a
    /// one-line short "text" block set >= HEAD_SZ x the body size is a heading.
    /// </summary>
    public static void LayerHeadings(List<Block> blocks, IReadOnlyList<Seg> segs, float[] sz, double body)
    {
        foreach (Block bl in blocks)
        {
            if (bl.Label is not ("heading" or "text") || bl.Segs.Count == 0) continue;
            string txt = BlockText(segs, bl);
            if (txt.Length == 0) continue;
            char lastc = txt[^1];
            if (bl.Label == "heading")
            {
                int first = Np.Cps(txt).FirstOrDefault(PyUnicode.IsAlpha, -1);
                if ((first >= 0 && PyUnicode.IsLower(first) && PyUpper(first) != char.ConvertFromUtf32(first)) || lastc is ',' or ';')
                    bl.Label = "text";
            }
            else if (body > 0 && LineCount(segs, bl) == 1 && PyUnicode.Split(txt).Length <= 12 && lastc is not ('.' or ',' or ';'))
            {
                if (SizeMedian(sz, segs, bl.Segs) >= HeadSz * body) bl.Label = "heading";
            }
        }
    }

    /// <summary>Python's <c>c.upper()</c> of one code point (full mappings for the letters that have one).</summary>
    private static string PyUpper(int cp) => cp switch
    {
        0xDF => "SS",
        0x149 => "\u02BCN",
        0x1F0 => "J\u030C",
        0x390 => "\u0399\u0308\u0301",
        0x3B0 => "\u03A5\u0308\u0301",
        0x587 => "\u0535\u0552",
        >= 0xFB00 and <= 0xFB06 => "\uFB00\uFB01\uFB02\uFB03\uFB04\uFB05\uFB06"[cp - 0xFB00] switch
        {
            '\uFB00' => "FF", '\uFB01' => "FI", '\uFB02' => "FL", '\uFB03' => "FFI", '\uFB04' => "FFL", _ => "ST",
        },
        _ => char.ConvertFromUtf32(cp).ToUpperInvariant(),
    };

    /// <summary><c>_display_furniture</c>: text layer: "furniture" in display type (>= FURN_HEAD x body) is a title.</summary>
    public static void DisplayFurniture(List<Block> blocks, IReadOnlyList<Seg> segs, float[] sz, double body)
    {
        if (body <= 0) return;
        foreach (Block bl in blocks)
            if (bl.Label == "page_furniture" && !IsLocked(bl) && SizeMedian(sz, segs, bl.Segs) >= FurnHead * body) bl.Label = "heading";
    }

    /// <summary><c>_list_headings</c>: a "list" of one short line (no sentence end) is a numbered / lettered heading.</summary>
    public static void ListHeadings(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        foreach (Block bl in blocks)
        {
            if (bl.Label != "list" || bl.Segs.Count != 1) continue;
            string txt = PyUnicode.Strip(segs[bl.Segs[0]].Text);
            if (txt.Length > 0 && PyUnicode.Split(txt).Length <= 10 && txt[^1] is not ('.' or ';' or ',')) bl.Label = "heading";
        }
    }

    /// <summary>
    /// <c>_display_blocks</c>: scans: a display formula ($$...$$ segment) inside a text / list block becomes its own
    /// equation block, the block's other lines split around it in reading order (an equation label on its line follows
    /// it as a text block). Replaces the list's contents, as Python's <c>blocks[:] = out</c>.
    /// </summary>
    public static void DisplayBlocks(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        var o = new List<Block>();
        foreach (Block bl in blocks)
        {
            List<int> disp = [.. bl.Segs.Where(i => segs[i].Text.StartsWith("$$", StringComparison.Ordinal))];
            if (disp.Count == 0 || (bl.Label is "table" or "figure" or "equation" && disp.Count == bl.Segs.Count))
            {
                if (disp.Count > 0 && disp.Count == bl.Segs.Count) bl.Label = "equation";
                o.Add(bl);
                continue;
            }

            var lab = new List<(int J, int I)>();   // an equation label on a display formula's line -> its own text block after it
            foreach (int i in disp)
            {
                float[] bi = segs[i].Box;
                foreach (int j in bl.Segs)
                {
                    if (disp.Contains(j) || lab.Any(e => e.J == j) || !EqLabelRe().IsMatch(PyUnicode.Strip(segs[j].Text))) continue;
                    float[] bj = segs[j].Box;
                    double ov = Math.Min((double)bi[3], bj[3]) - Math.Max((double)bi[1], bj[1]);
                    double cxj = ((double)bj[0] + bj[2]) / 2, wi = bi[2] - bi[0];
                    if (ov > 0.5 * Math.Max(1.0, (double)(bj[3] - bj[1])) && !((double)bi[0] + 0.25 * wi <= cxj && cxj <= (double)bi[2] - 0.25 * wi))
                        lab.Add((j, i));
                }
            }

            var run = new List<int>();

            void Flush(string label)
            {
                if (run.Count == 0) return;
                o.Add(new Block(label, [.. run], Box.Union(run.Select(i => segs[i].Box))));
                run.Clear();
            }

            if (bl.Label is "table" or "figure")
            {
                o.Add(bl);
                continue;
            }

            foreach (int i in bl.Segs)
            {
                if (lab.Any(e => e.J == i)) continue;
                if (disp.Contains(i))
                {
                    Flush(bl.Label);
                    run.Add(i);
                    Flush("equation");
                    run.AddRange(lab.Where(e => e.I == i).Select(e => e.J));
                    Flush("text");
                }
                else
                {
                    run.Add(i);
                }
            }

            Flush(bl.Label);
        }

        blocks.Clear();
        blocks.AddRange(o);
    }

    /// <summary><c>_word_equations</c>: scans: an "equation" block of plain words is a heading (one short line) or
    /// text.</summary>
    public static void WordEquations(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        const string ops = "=+<>^_\\/∑∫√≤≥±×";
        foreach (Block bl in blocks)
        {
            if (bl.Label != "equation" || bl.Segs.Count == 0) continue;
            string txt = BlockText(segs, bl);
            int al = Np.Cps(txt).Count(PyUnicode.IsAlpha), nonsp = Np.Cps(txt).Count(c => !PyUnicode.IsSpace(c));
            string[] words = PyUnicode.Split(txt);
            if (txt.Length > 0 && nonsp > 0 && (double)al / nonsp >= 0.8 && !txt.Any(c => ops.Contains(c))
                && (words.Length > 0 ? words.Max(Np.Len) : 0) >= 4)
                bl.Label = bl.Segs.Count == 1 && words.Length <= 6 ? "heading" : "text";
        }
    }

    /// <summary>
    /// <c>_scan_headings</c>: scans, from the OCR lines' heights: a one-line short text block in tall type is a heading
    /// (HEAD_OCR), and furniture in display type is a heading (FURN_OCR). (The lone-short-line rule, HEAD_SHORT, is off
    /// by default.)
    /// </summary>
    public static void ScanHeadings(List<Block> blocks, IReadOnlyList<Seg> segs)
    {
        List<double> hs = [.. segs.Where(s => s.Size != 0 && s.Source == "ocr").Select(s => (double)s.Size)];
        double med = hs.Count > 0 ? Np.Median(hs) : 0.0;
        foreach (Block bl in blocks)
        {
            if (bl.Label != "text" || bl.Segs.Count == 0) continue;
            string txt = BlockText(segs, bl);
            if (txt.Length > 0 && med > 0 && bl.Segs.Count == 1 && PyUnicode.Split(txt).Length <= 12 && txt[^1] is not ('.' or ',' or ';'))
                if ((double)segs[bl.Segs[0]].Size >= HeadOcr * med) bl.Label = "heading";
        }

        if (HeadShortOn)
        {
            foreach (Block bl in blocks)
            {
                if (bl.Label != "text" || bl.Segs.Count != 1) continue;
                string txt = PyUnicode.Strip(segs[bl.Segs[0]].Text);
                int al = Np.Cps(txt).Count(PyUnicode.IsAlpha);
                if (txt.Length > 0 && PyUnicode.Split(txt).Length <= HeadShort && Np.Len(txt) <= 30 && txt[^1] is not ('.' or ',' or ';' or ':')
                    && al >= 0.6 * Np.Cps(txt).Count(c => !PyUnicode.IsSpace(c)))
                    bl.Label = "heading";
            }
        }

        if (med > 0)
        {
            foreach (Block bl in blocks)
                if (bl.Label == "page_furniture" && bl.Segs.Count > 0 && !IsLocked(bl)
                    && Np.Median([.. bl.Segs.Select(si => (double)segs[si].Size)]) >= FurnOcr * med)
                    bl.Label = "heading";
        }
    }
}
