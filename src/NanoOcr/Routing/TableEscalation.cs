using NanoOcr.Tables;

namespace NanoOcr.Routing;

/// <summary>One table NanoOCR read, with what its table stages measured about it and the estimated risk that its structure
/// is wrong enough for PaddleOCR-VL to be worth its time.</summary>
/// <param name="Block">The table's index in <see cref="Page.Blocks"/> (reading order).</param>
/// <param name="Box">Its box (x0, y0, x1, y1, page pixels).</param>
/// <param name="Html">Its HTML as NanoOCR wrote it.</param>
/// <param name="Evidence">What the table stages measured.</param>
/// <param name="Real">The estimated probability that the block is a table at all (an annotator would draw one there).</param>
/// <param name="Wrong">The estimated probability, if it is a table, that PaddleOCR-VL reads its structure clearly better
/// (by more than 0.1 TEDS).</param>
/// <param name="Risk"><paramref name="Real"/> × <paramref name="Wrong"/>: the estimated probability that re-reading
/// it with PaddleOCR-VL pays (see <see cref="TableEscalation"/>).</param>
public sealed record TableQuality(int Block, float[] Box, string Html, TableEvidence Evidence, double Real, double Wrong, double Risk);

/// <summary>Whether a page's tables should be re-read by PaddleOCR-VL, and which.</summary>
/// <param name="Escalate">Re-read the page (or the regions in <see cref="Regions"/>) with PaddleOCR-VL.</param>
/// <param name="Tables">Every table NanoOCR read on the page, with its risk.</param>
/// <param name="Regions">The tables whose risk reached the threshold (re-read those regions if the engine can read a
/// crop; otherwise re-read the page).</param>
/// <param name="MissedTableRisk">The estimated probability that the page holds a table NanoOCR's layout did not find.</param>
/// <param name="Reason">Why, in words.</param>
public sealed record TableEscalationDecision(
    bool Escalate, IReadOnlyList<TableQuality> Tables, IReadOnlyList<TableQuality> Regions, double MissedTableRisk, string Reason);

/// <summary>Options of <see cref="TableEscalation"/>.</summary>
public sealed record TableEscalationOptions
{
    /// <summary>The defaults (the operating point chosen in <c>tools/tables/README.md</c>).</summary>
    public static TableEscalationOptions Default { get; } = new();

    /// <summary>A table whose <see cref="TableQuality.Risk"/> reaches this is re-read.</summary>
    public double Threshold { get; init; } = 0.6;

    /// <summary>Re-read a page whose <see cref="TableEscalationDecision.MissedTableRisk"/> reaches this (above 1: never).</summary>
    public double MissedTableThreshold { get; init; } = 0.6;
}

/// <summary>
/// A per-table confidence for NanoOCR's table structure: which tables PaddleOCR-VL should re-read. Needs pages read with
/// <see cref="NanoOcrOptions.TableQuality"/> (and, as routing recommends for tables, <see cref="NanoOcrOptions.SlaNet"/>).
/// Not Python's.
/// </summary>
public static class TableEscalation
{
    /// <summary>The names of <see cref="Features(TableEvidence)"/>, in order.</summary>
    public static IReadOnlyList<string> FeatureNames { get; } =
    [
        "conf_mean", "conf_min", "conf_low", "ocr_share",
        "area", "width", "height", "height_lines", "lines", "words",
        "myna_rows", "myna_cols", "myna_cells", "myna_empty", "myna_spans", "myna_ragged",
        "final_rows", "final_cols", "final_cells", "final_empty", "final_spans", "final_ragged", "words_per_cell",
        "amb_cell", "amb_row", "amb_col",
        "sl_read", "sl_tokens", "sl_trunc", "sl_score", "sl_min", "sl_low", "sl_rows", "sl_cols", "sl_empty", "sl_replaced",
        "rows_disagree", "cols_disagree",
        "layout_table", "layout_margin",
        "tables_on_page", "adj_tables", "adj_text", "tab_lines_out", "hrules", "vrules", "in_grid",
    ];

    /// <summary>The names of <see cref="PageFeatures"/>, in order.</summary>
    public static IReadOnlyList<string> PageFeatureNames { get; } =
    [
        "tables", "grids", "uncovered_grids", "uncovered_grid_share", "uncovered_rules", "tab_lines_out", "tab_lines_out_share",
        "lines", "page_conf", "type_table", "type_printed",
    ];

    /// <summary>A table's signals as numbers, in <see cref="FeatureNames"/> order.</summary>
    public static double[] Features(TableEvidence e)
    {
        ArgumentNullException.ThrowIfNull(e);
        static double L(double x) => System.Math.Log(1 + System.Math.Max(0, x));
        static double Dis(int a, int b) => a == 0 || b == 0 ? 0 : System.Math.Abs(System.Math.Log((double)a / b));
        TableShapeInfo m = e.NanoOcr, f = e.Final, s = e.SlaNet;
        return
        [
            e.MeanConfidence, e.MinConfidence, e.LowConfidenceShare, e.OcrShare,
            e.AreaShare, e.WidthShare, e.HeightShare, L(e.HeightLines), L(e.Lines), L(e.Words),
            L(m.Rows), L(m.Columns), L(m.Cells), m.EmptyShare, L(m.SpanCells), m.RaggedShare,
            L(f.Rows), L(f.Columns), L(f.Cells), f.EmptyShare, L(f.SpanCells), f.RaggedShare, (double)e.Words / System.Math.Max(1, f.Cells),
            e.CellAmbiguity, e.RowAmbiguity, e.ColumnAmbiguity,
            e.SlaNetRead ? 1 : 0, L(e.SlaNetTokens), e.SlaNetTruncated ? 1 : 0, e.SlaNetScore, e.SlaNetMinScore, e.SlaNetLowShare,
            L(s.Rows), L(s.Columns), s.EmptyShare, e.SlaNetReplaced ? 1 : 0,
            Dis(m.Rows, s.Rows), Dis(m.Columns, s.Columns),
            e.LayoutTable, e.LayoutMargin,
            e.TablesOnPage, e.AdjacentTables, e.AdjacentText, L(e.TableLinesOutside), L(e.HorizontalRules), L(e.VerticalRules), e.InGrid ? 1 : 0,
        ];
    }

    /// <summary>A page's table signals as numbers, in <see cref="PageFeatureNames"/> order (the page-type probabilities are
    /// -1 when the page was not classified).</summary>
    public static double[] PageFeatures(Page page)
    {
        ArgumentNullException.ThrowIfNull(page);
        PageTableEvidence e = page.TableEvidence ?? new PageTableEvidence();
        static double L(double x) => System.Math.Log(1 + System.Math.Max(0, x));
        return
        [
            e.TableBlocks, e.Grids, e.UncoveredGrids, e.UncoveredGridShare, L(e.UncoveredRules), L(e.TableLinesOutside), e.TableLinesOutsideShare,
            L(e.Lines), e.MeanConfidence,
            page.Type is { } t ? t[PageType.Table] : -1, page.Type is { } t2 ? t2[PageType.Printed] : -1,
        ];
    }

    /// <summary>The tables of a page read with <see cref="NanoOcrOptions.TableQuality"/>, each with its evidence and
    /// risk (empty when the page was read without it).</summary>
    public static IReadOnlyList<TableQuality> Tables(Page page)
    {
        ArgumentNullException.ThrowIfNull(page);
        var o = new List<TableQuality>();
        for (int i = 0; i < page.Blocks.Count; i++)
        {
            Block b = page.Blocks[i];
            if (b.Label != "table" || string.IsNullOrEmpty(b.Html) || b.TableEvidence is not { } e) continue;
            e.Final = TableShapeInfo.Of(b.Html);   // the HTML as written (a pass after the table stages may have edited it)
            var (real, wrong) = Probabilities(e);
            o.Add(new TableQuality(i, b.Box, b.Html, e, real, wrong, real * wrong));
        }

        return o;
    }

    // The fitted model (tools/tables/README.md: 115 OmniDocBench pages, 137 NanoOCR tables, 126 annotated tables; logistic
    // regressions, L2 1.0 on standardised features, refitted on every page after leave-one-page-out validation).
    // Real:  P(an annotated table) from the block's area share and whether it has two rows or more.
    // Wrong: P(PaddleOCR-VL's TEDS more than 0.1 above NanoOCR's | a real table) from the share of empty cells and the
    //        cells that span (log 1 + n): SLANet and NanoOCR leave cells empty when text and grid disagree.
    // Missed: P(a table NanoOCR's layout did not find) on a page without a table block, from the area of ruled grids no
    //        table covers, the share of lines WordGraph calls table outside tables, and the page-type model's table
    //        probability (a variant without it for unclassified pages).
    private const double RealIntercept = -3.9272, RealArea = 6.4234, RealRows = 4.1466;
    private const double WrongIntercept = -0.9075, WrongEmpty = 9.3648, WrongSpans = 0.7287;
    private const double MissedIntercept = -2.6105, MissedGrid = 4.5614, MissedLines = 2.0698, MissedType = 4.1391;
    private const double MissedInterceptNoType = -1.7067, MissedGridNoType = 5.7328, MissedLinesNoType = 2.2923;

    private static double Sigmoid(double z) => 1 / (1 + System.Math.Exp(-z));

    /// <summary>(<see cref="TableQuality.Real"/>, <see cref="TableQuality.Wrong"/>) of a table from its evidence.</summary>
    public static (double Real, double Wrong) Probabilities(TableEvidence evidence)
    {
        ArgumentNullException.ThrowIfNull(evidence);
        TableShapeInfo f = evidence.Final;
        double real = Sigmoid(RealIntercept + RealArea * evidence.AreaShare + RealRows * (f.Rows >= 2 ? 1 : 0));
        double wrong = Sigmoid(WrongIntercept + WrongEmpty * f.EmptyShare + WrongSpans * System.Math.Log(1 + f.SpanCells));
        return (real, wrong);
    }

    /// <summary>The estimated probability that re-reading this table with PaddleOCR-VL pays (<see cref="TableQuality.Risk"/>).</summary>
    public static double Risk(TableEvidence evidence)
    {
        var (real, wrong) = Probabilities(evidence);
        return real * wrong;
    }

    /// <summary>The estimated probability that the page holds a table NanoOCR's layout did not find: 0 on a page with a
    /// table block (or read without <see cref="NanoOcrOptions.TableQuality"/>).</summary>
    public static double MissedTableRisk(Page page)
    {
        ArgumentNullException.ThrowIfNull(page);
        if (page.TableEvidence is not { } e || e.TableBlocks > 0 || page.Blocks.Any(b => b.Label == "table" && !string.IsNullOrEmpty(b.Html)))
            return 0;
        return page.Type is { } t
            ? Sigmoid(MissedIntercept + MissedGrid * e.UncoveredGridShare + MissedLines * e.TableLinesOutsideShare + MissedType * t[PageType.Table])
            : Sigmoid(MissedInterceptNoType + MissedGridNoType * e.UncoveredGridShare + MissedLinesNoType * e.TableLinesOutsideShare);
    }

    /// <summary>Whether the page's tables should be re-read by PaddleOCR-VL.</summary>
    public static TableEscalationDecision Decide(Page page, TableEscalationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(page);
        options ??= TableEscalationOptions.Default;
        IReadOnlyList<TableQuality> tables = Tables(page);
        List<TableQuality> hot = [.. tables.Where(t => t.Risk >= options.Threshold)];
        double missed = MissedTableRisk(page);
        bool miss = missed >= options.MissedTableThreshold;
        string why = hot.Count > 0 ? $"{hot.Count} of {tables.Count} tables at risk {hot.Max(t => t.Risk):0.00} or more"
            : miss ? $"a table NanoOCR's layout may have missed (risk {missed:0.00})"
            : tables.Count > 0 ? $"{tables.Count} tables, highest risk {tables.Max(t => t.Risk):0.00}" : "no table";
        return new TableEscalationDecision(hot.Count > 0 || miss, tables, hot, missed, why);
    }

    /// <summary>Whether the page's tables should be re-read by PaddleOCR-VL.</summary>
    public static TableEscalationDecision Decide(OcrPage page, TableEscalationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(page);
        return Decide(page.Page, options);
    }
}
