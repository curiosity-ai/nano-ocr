namespace NanoOcr.Routing;

/// <summary>The OCR engines a router chooses between: NanoOCR, which reads every page first, and the two heavier engines a
/// page is handed to when it earns the time.</summary>
public enum OcrEngine
{
    /// <summary>NanoOCR's own reading (already made: routing a page here costs nothing more).</summary>
    NanoOcr,

    /// <summary>Florence-2 (<c>OCR_WITH_REGION</c>): scene photos. A few seconds a page.</summary>
    Florence2,

    /// <summary>PaddleOCR-VL 1.6: handwriting, text-dense photos and pages NanoOCR read poorly. Tens of seconds a page.</summary>
    PaddleOcrVL,
}

/// <summary>Where a page should be read.</summary>
/// <param name="Engine">The engine to read it with.</param>
/// <param name="SlaNet">
/// Whether NanoOCR's reading of this kind of page benefits from <see cref="NanoOcrOptions.SlaNet"/> (table structure from
/// SLANet_plus). It is a reader option, not a per-page one, and a page without a table pays nothing for it (~0.1 s a
/// table otherwise), so a router that reads every page with one <see cref="NanoOCR"/> simply turns it on; this flag says
/// where it matters.
/// </param>
/// <param name="Reason">Why, in words (the measurement behind the choice).</param>
public sealed record EngineRecommendation(OcrEngine Engine, bool SlaNet, string Reason);

/// <summary>
/// The engine each <see cref="PageCategory"/> should be read with when NanoOCR is the first reader and Florence-2 and
/// PaddleOCR-VL are available: the routing table, measured (<c>tools/routing/README.md</c>).
/// </summary>
/// <remarks>
/// <para>
/// A slow engine has to earn its time. Word F1 against ground truth and seconds per page for the engine alone, on a
/// 4-vCPU machine (NanoOCR's reading is paid on every page anyway):
/// </para>
/// <list type="table">
/// <listheader><term>pages</term><description>NanoOCR · Florence-2 · PaddleOCR-VL (int8)</description></listheader>
/// <item><term>printed (23)</term><description>0.944 (0.5 s) · 0.475 (34 s) · 0.944 (28 s)</description></item>
/// <item><term>forms, FUNSD (20)</term><description>0.886 (0.4 s) · 0.615 (18 s) · 0.877 (36 s)</description></item>
/// <item><term>pages with tables, OmniDocBench (24)</term><description>words 0.948 · — · 0.930; table TEDS 0.435 (0.439 with SLANet) · — · 0.951; 1.6 s · — · 74 s</description></item>
/// <item><term>handwritten pages, IAM (6)</term><description>0.373 (0.4 s) · 0.396 (10 s) · 0.859 (34 s)</description></item>
/// <item><term>receipt photos, CORD (20)</term><description>0.636 (1.0 s) · 0.749 (7 s) · 0.890 (14 s)</description></item>
/// <item><term>scene photos, Total-Text (30)</term><description>0.141 (0.7 s) · 0.662 (3.6 s) · 0.185 (2.8 s)</description></item>
/// </list>
/// <para>
/// Pages the classifier calls <see cref="PageCategory.Mixed"/> are mostly pages NanoOCR read with low confidence (or that
/// the model is unsure of and NanoOCR could not read well); on OmniDocBench those are where PaddleOCR-VL reads far better
/// (word F1 ~0.97 against ~0.6), so they go to it. Over 174 pages with ground truth the routed reading scores a mean word
/// F1 of 0.871 at 10.3 s a page, against 0.836 at 21.1 s for PicoOCR with its routes.
/// </para>
/// <para>
/// Tables are the one judgement call: PaddleOCR-VL's table structure is far better (TEDS 0.95 against 0.44 on pages with
/// tables) at 20-70 s a page, while its words are no better. The default keeps table pages with NanoOCR;
/// <c>preferTableStructure</c> sends <see cref="PageCategory.TableOrComplex"/> pages to PaddleOCR-VL (OmniDocBench sample,
/// routed: TEDS 0.649 → 0.852, 12 → 33 s a page). <see cref="Recommend(RoutedPage, TableEscalationOptions?)"/> re-reads
/// only the pages whose tables <see cref="TableEscalation"/> scores as likely wrong or missed.
/// </para>
/// <para>
/// When the recommended engine is not installed, fails, or returns nothing, NanoOCR's reading is the fallback: it has
/// already been made.
/// </para>
/// </remarks>
public static class PageRouting
{
    /// <summary>The recommendation for each category.</summary>
    public static IReadOnlyDictionary<PageCategory, EngineRecommendation> Table { get; } = new Dictionary<PageCategory, EngineRecommendation>
    {
        [PageCategory.PrintedText] = new(OcrEngine.NanoOcr, false,
            "printed text: NanoOCR reads it as well as PaddleOCR-VL (word F1 0.944 both) in a fiftieth of the time"),
        [PageCategory.TableOrComplex] = new(OcrEngine.NanoOcr, true,
            "tables and forms NanoOCR read confidently: NanoOCR's words are as good (FUNSD 0.886 against 0.877); SLANet adds table structure for ~0.1 s a table"),
        [PageCategory.Handwritten] = new(OcrEngine.PaddleOcrVL, false,
            "handwriting: PaddleOCR-VL word F1 0.859 against NanoOCR's 0.373 (IAM pages), worth its ~35 s"),
        [PageCategory.Mixed] = new(OcrEngine.PaddleOcrVL, false,
            "NanoOCR read it poorly or the page-type model is unsure: PaddleOCR-VL is the stronger reader"),
        [PageCategory.Photo] = new(OcrEngine.Florence2, false,
            "scene photo: Florence-2 word F1 0.662 against 0.185 (PaddleOCR-VL) and 0.141 (NanoOCR) on Total-Text"),
        [PageCategory.DocumentPhoto] = new(OcrEngine.PaddleOcrVL, false,
            "text-dense photo (a receipt, a photographed page): PaddleOCR-VL word F1 0.890 against Florence-2's 0.749 on CORD"),
    };

    private static readonly EngineRecommendation TableStructure = new(OcrEngine.PaddleOcrVL, false,
        "table page, structure preferred: PaddleOCR-VL table TEDS 0.95 against NanoOCR's 0.44, at 20-70 s a page");

    /// <summary>The recommendation for a category.</summary>
    /// <param name="category">The page's category.</param>
    /// <param name="preferTableStructure">Send <see cref="PageCategory.TableOrComplex"/> pages to PaddleOCR-VL for its
    /// table structure instead of keeping NanoOCR's reading (see the remarks).</param>
    public static EngineRecommendation Recommend(PageCategory category, bool preferTableStructure = false) =>
        preferTableStructure && category == PageCategory.TableOrComplex ? TableStructure : Table[category];

    /// <summary>The recommendation for a classified page.</summary>
    /// <param name="classification">The page's classification.</param>
    /// <param name="preferTableStructure">See <see cref="Recommend(PageCategory, bool)"/>.</param>
    public static EngineRecommendation Recommend(PageClassification classification, bool preferTableStructure = false)
    {
        ArgumentNullException.ThrowIfNull(classification);
        return Recommend(classification.Category, preferTableStructure);
    }

    /// <summary>The recommendation for a routed page.</summary>
    /// <param name="page">The routed page.</param>
    /// <param name="preferTableStructure">See <see cref="Recommend(PageCategory, bool)"/>.</param>
    public static EngineRecommendation Recommend(RoutedPage page, bool preferTableStructure = false)
    {
        ArgumentNullException.ThrowIfNull(page);
        return Recommend(page.Category, preferTableStructure);
    }

    /// <summary>
    /// The recommendation for a routed page, with its tables checked: a page the table says NanoOCR should keep goes to
    /// PaddleOCR-VL when <see cref="TableEscalation.Decide(Page, TableEscalationOptions?)"/> finds a table NanoOCR likely
    /// read wrong (or one its layout likely missed). The page must have been read with
    /// <see cref="NanoOcrOptions.TableQuality"/> (and <see cref="NanoOcrOptions.SlaNet"/>, which the model was fitted
    /// with); without the evidence no table escalates and this is <see cref="Recommend(RoutedPage, bool)"/>.
    /// </summary>
    /// <param name="page">The routed page.</param>
    /// <param name="tables">The escalation thresholds (null: <see cref="TableEscalationOptions.Default"/>).</param>
    public static EngineRecommendation Recommend(RoutedPage page, TableEscalationOptions? tables)
    {
        ArgumentNullException.ThrowIfNull(page);
        EngineRecommendation r = Recommend(page.Category);
        if (r.Engine != OcrEngine.NanoOcr) return r;
        TableEscalationDecision d = TableEscalation.Decide(page.Ocr.Page, tables);
        return d.Escalate ? new EngineRecommendation(OcrEngine.PaddleOcrVL, false, "table structure likely wrong: " + d.Reason) : r;
    }
}
