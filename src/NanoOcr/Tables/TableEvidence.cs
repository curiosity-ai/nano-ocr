using System.Globalization;
using System.Text.RegularExpressions;
using NanoOcr.Core;

namespace NanoOcr.Tables;

/// <summary>
/// The shape of a table's HTML: rows, columns (the widest row, spans counted), cells, the share of empty cells, cells
/// that span, and the share of rows the cells (spans placed on a grid) leave short of the full width.
/// </summary>
public sealed record TableShapeInfo(int Rows, int Columns, int Cells, double EmptyShare, int SpanCells, double RaggedShare)
{
    /// <summary>No table.</summary>
    public static TableShapeInfo None { get; } = new(0, 0, 0, 0, 0, 0);

    /// <summary>The shape of <paramref name="html"/> (null or empty: <see cref="None"/>).</summary>
    public static TableShapeInfo Of(string? html)
    {
        if (string.IsNullOrEmpty(html)) return None;
        var rows = new List<List<(int R, int C, bool Empty)>>();
        foreach (Match r in Patterns.Row().Matches(html))
        {
            var cs = new List<(int, int, bool)>();
            foreach (Match c in Patterns.Cell().Matches(r.Groups[1].Value))
            {
                string a = c.Groups[1].Value;
                int rs = Patterns.Rowspan().Match(a) is { Success: true } m1 ? int.Parse(m1.Groups[1].Value, CultureInfo.InvariantCulture) : 1;
                int cs1 = Patterns.Colspan().Match(a) is { Success: true } m2 ? int.Parse(m2.Groups[1].Value, CultureInfo.InvariantCulture) : 1;
                bool blank = PyUnicode.Strip(System.Net.WebUtility.HtmlDecode(Patterns.Tag().Replace(c.Groups[2].Value, ""))).Length == 0;
                cs.Add((System.Math.Max(1, rs), System.Math.Max(1, cs1), blank));
            }

            rows.Add(cs);
        }

        int nr = rows.Count;
        if (nr == 0) return None;
        // place the cells on a grid, as a browser does, to find the width and the rows left short
        var taken = new List<HashSet<int>>();
        for (int i = 0; i < nr; i++) taken.Add([]);
        int width = 0;
        for (int i = 0; i < nr; i++)
        {
            int col = 0;
            foreach (var (rs, cs, _) in rows[i])
            {
                while (taken[i].Contains(col)) col++;
                for (int dr = 0; dr < rs && i + dr < nr; dr++)
                    for (int dc = 0; dc < cs; dc++) taken[i + dr].Add(col + dc);
                col += cs;
            }

            width = System.Math.Max(width, taken[i].Count == 0 ? 0 : taken[i].Max() + 1);
        }

        int ragged = taken.Count(t => t.Count < width);
        int cells = rows.Sum(r => r.Count);
        int empty = rows.Sum(r => r.Count(c => c.Empty));
        int spans = rows.Sum(r => r.Count(c => c.R > 1 || c.C > 1));
        return new TableShapeInfo(nr, width, cells, (double)empty / System.Math.Max(1, cells), spans, (double)ragged / nr);
    }
}

/// <summary>
/// What NanoOCR's table stages measured about one table block (<see cref="NanoOcrOptions.TableQuality"/>): the inputs of
/// <see cref="Routing.TableEscalation"/>. Not Python's. Shares are 0..1; lengths are in median text-line heights of the
/// page (<c>unit</c>) unless named otherwise.
/// </summary>
public sealed class TableEvidence
{
    // ---- the table pass (WordGraph's table head blended with TabNet)

    /// <summary>The structure NanoOCR's own table pass gave the block (before SLANet).</summary>
    public TableShapeInfo NanoOcr { get; set; } = TableShapeInfo.None;

    /// <summary>Mean <c>1 - |2p - 1|</c> over the table pass's same-cell word pairs (0: every pair decided, 1: all at 0.5).</summary>
    public double CellAmbiguity { get; set; }

    /// <summary>The same over same-row pairs.</summary>
    public double RowAmbiguity { get; set; }

    /// <summary>The same over same-column pairs.</summary>
    public double ColumnAmbiguity { get; set; }

    // ---- SLANet (NanoOcrOptions.SlaNet)

    /// <summary>SLANet read the block.</summary>
    public bool SlaNetRead { get; set; }

    /// <summary>Structure tokens SLANet produced.</summary>
    public int SlaNetTokens { get; set; }

    /// <summary>SLANet stopped at its token limit (the table is longer than it can describe).</summary>
    public bool SlaNetTruncated { get; set; }

    /// <summary>Mean probability of SLANet's tokens.</summary>
    public double SlaNetScore { get; set; }

    /// <summary>Lowest probability of a SLANet token.</summary>
    public double SlaNetMinScore { get; set; }

    /// <summary>Share of SLANet's tokens below 0.9.</summary>
    public double SlaNetLowShare { get; set; }

    /// <summary>SLANet's table filled with NanoOCR's text (whether or not it was kept).</summary>
    public TableShapeInfo SlaNet { get; set; } = TableShapeInfo.None;

    /// <summary>The gate kept SLANet's table (it is the block's HTML).</summary>
    public bool SlaNetReplaced { get; set; }

    // ---- the block on its page (TableSignals.Measure)

    /// <summary>The structure of the block's final HTML.</summary>
    public TableShapeInfo Final { get; set; } = TableShapeInfo.None;

    /// <summary>The block's area over the page's.</summary>
    public double AreaShare { get; set; }

    /// <summary>The block's width over the page's.</summary>
    public double WidthShare { get; set; }

    /// <summary>The block's height over the page's.</summary>
    public double HeightShare { get; set; }

    /// <summary>Segments (lines) in the block.</summary>
    public int Lines { get; set; }

    /// <summary>Words with ink in the block.</summary>
    public int Words { get; set; }

    /// <summary>Share of the block's segments read by OCR (the rest come from the text layer, at confidence 1).</summary>
    public double OcrShare { get; set; }

    /// <summary>Mean recognition confidence of the block's segments.</summary>
    public double MeanConfidence { get; set; }

    /// <summary>Lowest recognition confidence of a segment.</summary>
    public double MinConfidence { get; set; }

    /// <summary>Share of segments read below 0.8.</summary>
    public double LowConfidenceShare { get; set; }

    /// <summary>WordGraph's table probability of the block's segments (word-weighted mean).</summary>
    public double LayoutTable { get; set; }

    /// <summary>WordGraph's table probability less its best other class, over the block's summed probabilities.</summary>
    public double LayoutMargin { get; set; }

    /// <summary>Table blocks on the page (this one included).</summary>
    public int TablesOnPage { get; set; }

    /// <summary>Other table blocks next to this one (overlapping it in one axis, within three line heights in the other):
    /// a table split into fragments.</summary>
    public int AdjacentTables { get; set; }

    /// <summary>Non-table blocks (not headers, footers or captions) directly above or below the block (within 1.5 line heights) and
    /// within its columns: rows the layout may have left out.</summary>
    public int AdjacentText { get; set; }

    /// <summary>Lines outside the block whose WordGraph label is table and that lie beside it (within three line heights).</summary>
    public int TableLinesOutside { get; set; }

    /// <summary>Horizontal ruling lines across at least half the block.</summary>
    public int HorizontalRules { get; set; }

    /// <summary>Vertical ruling lines down at least half the block.</summary>
    public int VerticalRules { get; set; }

    /// <summary>The block lies in a ruled grid (horizontal and vertical rules crossing).</summary>
    public bool InGrid { get; set; }

    /// <summary>The block's height in median line heights.</summary>
    public double HeightLines { get; set; }
}

/// <summary>Page-level table signals (<see cref="NanoOcrOptions.TableQuality"/>): evidence of a table NanoOCR's layout did
/// not find. Not Python's.</summary>
public sealed class PageTableEvidence
{
    /// <summary>Table blocks on the page.</summary>
    public int TableBlocks { get; set; }

    /// <summary>Ruled grids (three or more horizontal and vertical rules crossing) on the page.</summary>
    public int Grids { get; set; }

    /// <summary>Ruled grids no table block covers (half or more of the grid's area outside every table block).</summary>
    public int UncoveredGrids { get; set; }

    /// <summary>Their area over the page's.</summary>
    public double UncoveredGridShare { get; set; }

    /// <summary>Long horizontal rules (a third of the page wide or more) outside every table block.</summary>
    public int UncoveredRules { get; set; }

    /// <summary>Lines outside table blocks whose WordGraph table probability is over 0.5.</summary>
    public int TableLinesOutside { get; set; }

    /// <summary>Their share of the page's lines.</summary>
    public double TableLinesOutsideShare { get; set; }

    /// <summary>Lines on the page.</summary>
    public int Lines { get; set; }

    /// <summary>Mean recognition confidence of the page's lines.</summary>
    public double MeanConfidence { get; set; }

    /// <summary>The evidence of two frames of one page (a text page with a part running sideways), added.</summary>
    public static PageTableEvidence Combine(PageTableEvidence? a, PageTableEvidence b)
    {
        if (a is null) return b;
        int n = a.Lines + b.Lines;
        return new PageTableEvidence
        {
            TableBlocks = a.TableBlocks + b.TableBlocks,
            Grids = a.Grids + b.Grids,
            UncoveredGrids = a.UncoveredGrids + b.UncoveredGrids,
            UncoveredGridShare = a.UncoveredGridShare + b.UncoveredGridShare,
            UncoveredRules = a.UncoveredRules + b.UncoveredRules,
            TableLinesOutside = a.TableLinesOutside + b.TableLinesOutside,
            TableLinesOutsideShare = (double)(a.TableLinesOutside + b.TableLinesOutside) / System.Math.Max(1, n),
            Lines = n,
            MeanConfidence = n == 0 ? 0 : (a.MeanConfidence * a.Lines + b.MeanConfidence * b.Lines) / n,
        };
    }
}

/// <summary>The table-quality measurements of one upright frame (<see cref="NanoOcrOptions.TableQuality"/>). Not Python's.</summary>
public static class TableSignals
{
    private static readonly int TableClass = Array.IndexOf(WordGraph.Classes, "Table");

    /// <summary>
    /// Fills each table block's <see cref="TableEvidence"/> (created when missing) with its place on the frame, and
    /// returns the frame's page-level evidence. <paramref name="rules"/>: the frame's ruling lines (<c>Rules.FindRules</c>)
    /// and the median line height they were found with, when known.
    /// </summary>
    public static PageTableEvidence Measure(int W, int H, IReadOnlyList<Seg> segs, IReadOnlyList<Block> blocks,
        (float[][] Hr, float[][] Vr, double Unit)? rules)
    {
        double unit = rules?.Unit ?? (segs.Count > 0 ? FastNp.Median(segs.Select(s => s.Box[3] - s.Box[1]).ToArray()) : 10.0);
        unit = System.Math.Max(unit, 1.0);
        double pageArea = System.Math.Max(1.0, (double)W * H);
        float[][] hr = rules?.Hr ?? [], vr = rules?.Vr ?? [];
        List<Block> tabs = [.. blocks.Where(b => b.Label == "table" && !string.IsNullOrEmpty(b.Html))];
        var inTable = tabs.SelectMany(b => b.Segs).ToHashSet();
        List<(double X0, double Y0, double X1, double Y1)> grids = hr.Length > 0 && vr.Length > 0 ? BlockRules.GridRegions(hr, vr, unit) : [];

        static double Ov(double a0, double a1, double b0, double b1) => System.Math.Max(0.0, System.Math.Min(a1, b1) - System.Math.Max(a0, b0));

        foreach (Block bl in tabs)
        {
            TableEvidence ev = bl.TableEvidence ??= new TableEvidence();
            float[] b = bl.Box;
            double bw = System.Math.Max(1.0, b[2] - b[0]), bh = System.Math.Max(1.0, b[3] - b[1]);
            ev.Final = TableShapeInfo.Of(bl.Html);
            ev.AreaShare = bw * bh / pageArea;
            ev.WidthShare = bw / System.Math.Max(1, W);
            ev.HeightShare = bh / System.Math.Max(1, H);
            ev.HeightLines = bh / unit;
            ev.Lines = bl.Segs.Count;
            ev.Words = bl.Segs.Sum(i => segs[i].Words.Count(w => PyUnicode.Strip(w.Text).Length > 0));
            if (bl.Segs.Count > 0)
            {
                double[] conf = [.. bl.Segs.Select(i => segs[i].Conf)];
                ev.OcrShare = (double)bl.Segs.Count(i => segs[i].Source == "ocr") / bl.Segs.Count;
                ev.MeanConfidence = conf.Average();
                ev.MinConfidence = conf.Min();
                ev.LowConfidenceShare = (double)conf.Count(c => c < 0.8) / conf.Length;
            }

            // WordGraph: the block's summed class probabilities (segments weighted by their words)
            var sum = new double[WordGraph.Classes.Length];
            double wsum = 0;
            foreach (int i in bl.Segs)
            {
                if (segs[i].WgProbs is not { } p) continue;
                double w = System.Math.Max(1, segs[i].Words.Count);
                for (int c = 0; c < sum.Length; c++) sum[c] += w * p[c];
                wsum += w;
            }

            if (wsum > 0)
            {
                ev.LayoutTable = sum[TableClass] / wsum;
                double other = 0;
                for (int c = 0; c < sum.Length; c++)
                    if (c != TableClass) other = System.Math.Max(other, sum[c]);
                ev.LayoutMargin = (sum[TableClass] - other) / wsum;
            }

            ev.TablesOnPage = tabs.Count;
            double near = 3 * unit;
            ev.AdjacentTables = tabs.Count(o => o != bl && Adjacent(b, o.Box, near));
            ev.AdjacentText = blocks.Count(o => o.Label is not ("table" or "page_furniture" or "caption" or "figure")
                                                && !o.Segs.All(inTable.Contains)
                                                && VerticallyNext(b, o.Box, 1.5 * unit));
            ev.TableLinesOutside = Enumerable.Range(0, segs.Count).Count(i => !inTable.Contains(i)
                                                                             && segs[i].WgProbs is { } p && p[TableClass] > 0.5f
                                                                             && Adjacent(b, segs[i].Box, near));
            ev.HorizontalRules = hr.Count(r => (r[1] + r[3]) / 2 >= b[1] - 0.5 * unit && (r[1] + r[3]) / 2 <= b[3] + 0.5 * unit
                                               && Ov(r[0], r[2], b[0], b[2]) >= 0.5 * bw);
            ev.VerticalRules = vr.Count(r => (r[0] + r[2]) / 2 >= b[0] - 0.5 * unit && (r[0] + r[2]) / 2 <= b[2] + 0.5 * unit
                                             && Ov(r[1], r[3], b[1], b[3]) >= 0.5 * bh);
            ev.InGrid = grids.Any(g => Ov(g.X0, g.X1, b[0], b[2]) * Ov(g.Y0, g.Y1, b[1], b[3]) >= 0.5 * bw * bh);
        }

        var pe = new PageTableEvidence { TableBlocks = tabs.Count, Grids = grids.Count, Lines = segs.Count };
        foreach (var g in grids)
        {
            double ga = System.Math.Max(1.0, (g.X1 - g.X0) * (g.Y1 - g.Y0));
            double cov = tabs.Sum(t => Ov(g.X0, g.X1, t.Box[0], t.Box[2]) * Ov(g.Y0, g.Y1, t.Box[1], t.Box[3]));
            if (cov < 0.5 * ga)
            {
                pe.UncoveredGrids++;
                pe.UncoveredGridShare += ga / pageArea;
            }
        }

        pe.UncoveredRules = hr.Count(r => r[2] - r[0] >= W / 3.0
                                          && !tabs.Any(t => (r[1] + r[3]) / 2 >= t.Box[1] - unit && (r[1] + r[3]) / 2 <= t.Box[3] + unit));
        pe.TableLinesOutside = Enumerable.Range(0, segs.Count).Count(i => !inTable.Contains(i) && segs[i].WgProbs is { } p && p[TableClass] > 0.5f);
        pe.TableLinesOutsideShare = (double)pe.TableLinesOutside / System.Math.Max(1, segs.Count);
        pe.MeanConfidence = segs.Count > 0 ? segs.Average(s => s.Conf) : 0;
        return pe;
    }

    private static bool Adjacent(float[] a, float[] b, double near)
    {
        double ox = System.Math.Min(a[2], b[2]) - System.Math.Max(a[0], b[0]);
        double oy = System.Math.Min(a[3], b[3]) - System.Math.Max(a[1], b[1]);
        return (ox > 0 && oy > -near) || (oy > 0 && ox > -near);
    }

    private static bool VerticallyNext(float[] t, float[] o, double near)
    {
        double ow = System.Math.Max(1.0, o[2] - o[0]);
        double ox = System.Math.Min(t[2], o[2]) - System.Math.Max(t[0], o[0]);
        if (ox < 0.5 * ow) return false;
        double gap = o[1] >= t[3] ? o[1] - t[3] : t[1] >= o[3] ? t[1] - o[3] : -1;
        return gap >= 0 && gap <= near;
    }
}

internal static partial class Patterns
{
    [GeneratedRegex("<tr[^>]*>(.*?)</tr>", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    internal static partial Regex Row();

    [GeneratedRegex("<t[dh]([^>]*)>(.*?)</t[dh]>", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    internal static partial Regex Cell();

    [GeneratedRegex("colspan=\"(\\d+)\"", RegexOptions.CultureInvariant)]
    internal static partial Regex Colspan();

    [GeneratedRegex("rowspan=\"(\\d+)\"", RegexOptions.CultureInvariant)]
    internal static partial Regex Rowspan();

    [GeneratedRegex("<[^>]+>", RegexOptions.CultureInvariant)]
    internal static partial Regex Tag();
}
