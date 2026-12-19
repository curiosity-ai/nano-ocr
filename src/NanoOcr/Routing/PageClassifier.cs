namespace NanoOcr.Routing;

// Ported from PicoOCR (pico/ in this repository, Apache-2.0): pico/src/PicoOcr/Routing/PageClassifier.cs. The signals are
// taken from NanoOCR's page (its segments and blocks) instead of PicoOCR's. The model-based path (the default) was
// recalibrated on NanoOCR's readings for the routing table of PageRouting (tools/routing/README.md); the reading-only rules
// keep PicoOCR's thresholds.

/// <summary>What kind of page a <see cref="PageClassifier"/> takes a page for.</summary>
public enum PageCategory
{
    /// <summary>Printed text NanoOCR reads confidently: paragraphs, headings, lists, columns.</summary>
    PrintedText,

    /// <summary>Most of the page is text NanoOCR cannot read, written large and in long strokes.</summary>
    Handwritten,

    /// <summary>Printed, but most of its lines sit in tables or forms.</summary>
    TableOrComplex,

    /// <summary>The signals disagree or sit near a threshold; also pages with almost no text.</summary>
    Mixed,

    /// <summary>
    /// A camera photo — a scene, a sign, a receipt or a page photographed rather than scanned. Only
    /// the page-type model calls a page this (<see cref="NanoOcrOptions.ClassifyPages"/>): the
    /// reading alone cannot tell a photo with little text from an almost empty page.
    /// </summary>
    Photo,

    /// <summary>
    /// A camera photo dense with text NanoOCR could read — a receipt, a page photographed rather than scanned: the
    /// page-type model says photo, and NanoOCR found at least <see cref="PageClassifierOptions.DocumentPhotoLines"/> lines
    /// at a confidence of <see cref="PageClassifierOptions.DocumentPhotoConfidence"/> or more. Only with the model.
    /// </summary>
    DocumentPhoto,
}

/// <summary>
/// What a page's NanoOCR reading says about it; every figure is a share or relative to the page,
/// so it does not depend on the resolution.
/// </summary>
/// <param name="Lines">Text lines found.</param>
/// <param name="Confidence">Mean line confidence, weighted by characters read.</param>
/// <param name="LowConfidenceShare">Share of lines below <see cref="PageClassifierOptions.LowConfidence"/>.</param>
/// <param name="TableShare">Share of lines in <c>Table</c> or <c>Form</c> blocks.</param>
/// <param name="Tables">Tables of at least two rows and two columns.</param>
/// <param name="LineHeight">Median line height over the page height.</param>
/// <param name="WideLineShare">Share of lines wider than <see cref="PageClassifierOptions.WideLine"/> of the page width.</param>
/// <param name="TextLayer">The page was read from a PDF text layer (born digital).</param>
/// <param name="Type">The page-type model's verdict, when the page was classified (<see cref="NanoOcrOptions.ClassifyPages"/>).</param>
/// <param name="HandwritingShare">Share of lines NanoOCR's handwriting reader read (<see cref="Seg.Hw"/>).</param>
public sealed record PageSignals(
    int Lines,
    double Confidence,
    double LowConfidenceShare,
    double TableShare,
    int Tables,
    double LineHeight,
    double WideLineShare,
    bool TextLayer,
    PageTypePrediction? Type = null,
    double HandwritingShare = 0);

/// <summary>A page's category, the signals behind it, and the rule that decided.</summary>
/// <param name="Category">The category.</param>
/// <param name="Signals">The measured signals.</param>
/// <param name="Reason">The deciding rule, in words.</param>
public sealed record PageClassification(PageCategory Category, PageSignals Signals, string Reason);

/// <summary>The thresholds of <see cref="PageClassifier"/>.</summary>
public sealed record PageClassifierOptions
{
    /// <summary>The calibrated defaults (see <see cref="PageClassifier"/>).</summary>
    public static PageClassifierOptions Default { get; } = new();

    /// <summary>Fewer lines than this: <see cref="PageCategory.Mixed"/>.</summary>
    public int MinLines { get; init; } = 3;

    /// <summary>A line below this confidence counts as unread.</summary>
    public double LowConfidence { get; init; } = 0.6;

    /// <summary>A page is mostly unread when this share of its lines is…</summary>
    public double UnreadShare { get; init; } = 0.45;

    /// <summary>…and its confidence is below this.</summary>
    public double UnreadConfidence { get; init; } = 0.75;

    /// <summary>An unread page is handwritten when its median line is this tall (of the page height)…</summary>
    public double HandwritingLineHeight { get; init; } = 0.012;

    /// <summary>…or this share of its lines are wide.</summary>
    public double HandwritingWideShare { get; init; } = 0.08;

    /// <summary>A line wider than this share of the page width is wide.</summary>
    public double WideLine { get; init; } = 0.25;

    /// <summary>This share of lines in tables or forms: <see cref="PageCategory.TableOrComplex"/>.</summary>
    public double TableShare { get; init; } = 0.25;

    /// <summary>
    /// NanoOCR read a page well when its confidence is at least this… A printed or table page read below it is
    /// <see cref="PageCategory.Mixed"/> (a stronger reader is worth the time). Recalibrated on NanoOCR's readings
    /// (<c>tools/routing/README.md</c>): on OmniDocBench the pages below 0.85 are where PaddleOCR-VL reads far better
    /// (word F1 ~0.97 against ~0.6), above 0.9 the two read alike; 0.85 happens to be PicoOCR's number too.
    /// </summary>
    public double PrintedConfidence { get; init; } = 0.85;

    /// <summary>…and at most this share of its lines are unread.</summary>
    public double PrintedUnreadShare { get; init; } = 0.35;

    /// <summary>
    /// Whether the low-confidence check (<see cref="PrintedConfidence"/>, <see cref="PrintedUnreadShare"/>) also
    /// applies to pages the model calls tables. On by default: with NanoOCR reading table pages it decides much of the
    /// routed pages' accuracy (OmniDocBench sample, routed: all-content word F1 0.946 without it, 0.971 with it, against
    /// 0.942 for PaddleOCR-VL on every page). PicoOCR checked printed pages only (its tables all went to a VLM).
    /// </summary>
    public bool CheckTableReading { get; init; } = true;

    /// <summary>
    /// Decide with the page-type model's verdict when the page carries one (the default); false
    /// uses the reading-based rules alone.
    /// </summary>
    public bool UseModel { get; init; } = true;

    /// <summary>
    /// The page-type model must be at least this sure, or the page is <see cref="PageCategory.Mixed"/> (unless
    /// <see cref="UnsureUsesReading"/> takes it). 0.4 was the best of 0.3-0.6 on the tuning half of the 610 held-out pages.
    /// </summary>
    public double ModelConfidence { get; init; } = 0.4;

    /// <summary>
    /// When the model is unsure but its best guess is printed or table and NanoOCR read the page well (the
    /// low-confidence check passes), keep NanoOCR's reading (<see cref="PageCategory.PrintedText"/> or
    /// <see cref="PageCategory.TableOrComplex"/>) instead of calling the page <see cref="PageCategory.Mixed"/>. An unsure
    /// verdict on handwriting or a photo stays Mixed: NanoOCR's handwriting reader is confident even when wrong.
    /// </summary>
    public bool UnsureUsesReading { get; init; } = true;

    /// <summary>
    /// A photo with at least this many lines read at <see cref="DocumentPhotoConfidence"/> or more is a
    /// <see cref="PageCategory.DocumentPhoto"/> (a receipt, a photographed page); fewer, a scene
    /// (<see cref="PageCategory.Photo"/>). 0 turns the split off. On CORD receipts and Total-Text scenes (full
    /// resolution) the split takes receipt word F1 from 0.749 (all to Florence-2) to 0.831 and costs scenes 0.006.
    /// </summary>
    public int DocumentPhotoLines { get; init; } = 10;

    /// <summary>The confidence a <see cref="PageCategory.DocumentPhoto"/> reading needs (see <see cref="DocumentPhotoLines"/>).</summary>
    public double DocumentPhotoConfidence { get; init; } = 0.7;

    /// <summary>
    /// A photo NanoOCR read with this confidence or more over <see cref="DocumentPhotoLines"/> lines is printed text the
    /// model took for a photo (colour magazine and newspaper pages, slides): <see cref="PageCategory.PrintedText"/>.
    /// </summary>
    public double PhotoPrintedConfidence { get; init; } = 0.95;
}

/// <summary>
/// Sorts a page into a <see cref="PageCategory"/>: from the page-type model's verdict when the page
/// carries one (<see cref="NanoOcrOptions.ClassifyPages"/>), checked against the reading; from its
/// NanoOCR reading alone otherwise, which costs nothing beyond reading the page.
/// </summary>
/// <remarks>
/// <para>
/// The reading-based rules, used without the model:
/// </para>
/// <para>
/// The recognizer is trained on print, so handwriting comes back mostly unread or at low
/// confidence; what tells it from a degraded print or a fax is its size — tall lines, and long
/// connected strokes the detector takes for wide lines. Tables and forms are the layout's
/// <c>table</c> and <c>form</c> blocks. A page between the thresholds is
/// <see cref="PageCategory.Mixed"/>, which a router sends to its fallback.
/// </para>
/// <para>
/// PicoOCR calibrated the reading-only thresholds on RVL-CDIP with PicoOCR's readings (its <c>PageClassifier</c>
/// documents the figures); they are kept as they were. With the page-type model (<see cref="PageTypeModel"/>, the
/// default whenever the page was classified) the decision is the model's, checked against NanoOCR's reading; those checks
/// were recalibrated on NanoOCR's readings for <see cref="PageRouting"/>'s table (NanoOCR for print and tables, PaddleOCR-VL
/// for handwriting, text-dense photos and poorly read pages, Florence-2 for scenes; <c>tools/routing/README.md</c>). On
/// the 610 held-out pages of PicoOCR's <c>tools/pagetype</c> (RVL-CDIP scans, IAM handwriting, photos; thresholds tuned on
/// one half, reported on the other) 84.3% reach the engine of their class against 81.4% with PicoOCR's checks; on 174
/// pages with ground truth (printed, OmniDocBench, forms, handwriting, receipts, scenes) the routed reading scores a mean
/// word F1 of 0.871 at 10.3 s a page, against 0.836 at 21.1 s for PicoOCR with its routes and 0.804 at 41 s for
/// PaddleOCR-VL on every page. A classifier of your own can replace this one in <see cref="PageRouter{TOutput}"/>.
/// </para>
/// </remarks>
public static class PageClassifier
{
    /// <summary>Classifies a page from its reading.</summary>
    /// <param name="result">The page's NanoOCR result.</param>
    /// <param name="options">Thresholds; <see cref="PageClassifierOptions.Default"/> when omitted.</param>
    public static PageClassification Classify(OcrPage result, PageClassifierOptions? options = null) =>
        Classify(result.Page, options);

    /// <summary>Classifies a page from its reading.</summary>
    /// <param name="page">The page.</param>
    /// <param name="options">Thresholds; <see cref="PageClassifierOptions.Default"/> when omitted.</param>
    public static PageClassification Classify(Page page, PageClassifierOptions? options = null)
    {
        PageClassifierOptions o = options ?? PageClassifierOptions.Default;
        PageSignals s = Signals(page, o);

        // A text layer was read exactly, whatever the page looks like: the model's word is taken on
        // what kind of print it is, not on whether it is print at all.
        if (o.UseModel && s.Type is { } type && (!s.TextLayer || type.Type is PageType.Printed or PageType.Table))
        {
            return FromModel(s, type, o);
        }

        if (s.Lines < o.MinLines)
        {
            return new(PageCategory.Mixed, s, $"{s.Lines} lines of text");
        }

        if (!s.TextLayer && s.LowConfidenceShare >= o.UnreadShare && s.Confidence < o.UnreadConfidence)
        {
            return s.LineHeight >= o.HandwritingLineHeight || s.WideLineShare >= o.HandwritingWideShare
                ? new(PageCategory.Handwritten, s, "mostly unread, in large or long strokes")
                : new(PageCategory.Mixed, s, "mostly unread, in small type: degraded print or noise");
        }

        if (s.TableShare >= o.TableShare)
        {
            return new(PageCategory.TableOrComplex, s, $"{s.TableShare:P0} of the lines in tables or forms");
        }

        if (s.Confidence < o.PrintedConfidence || s.LowConfidenceShare >= o.PrintedUnreadShare)
        {
            return new(PageCategory.Mixed, s, "printed, but read with low confidence");
        }

        return new(PageCategory.PrintedText, s, "printed text read confidently");
    }

    /// <summary>
    /// The page-type model's verdict, checked against the reading where the reading knows better: a printed or table
    /// page NanoOCR read with low confidence is a degraded scan, an unusual script or a page NanoOCR's layout misread, and
    /// goes to the fallback like any other page NanoOCR is unsure of; an unsure verdict on a page NanoOCR read well keeps
    /// NanoOCR's reading; a photo dense with well-read lines is a photographed document.
    /// </summary>
    private static PageClassification FromModel(PageSignals s, PageTypePrediction type, PageClassifierOptions o)
    {
        string verdict = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"page-type model: {type.Type.ToString().ToLowerInvariant()} ({type.Confidence:0.00})");
        bool poor = s.Lines >= o.MinLines && (s.Confidence < o.PrintedConfidence || s.LowConfidenceShare >= o.PrintedUnreadShare);
        if (type.Confidence < o.ModelConfidence)
        {
            if (o.UnsureUsesReading && s.Lines >= o.MinLines && !poor && type.Type is PageType.Printed or PageType.Table)
            {
                return new(type.Type == PageType.Table ? PageCategory.TableOrComplex : PageCategory.PrintedText, s, verdict + ", unsure, but read confidently");
            }

            return new(PageCategory.Mixed, s, verdict + ", unsure");
        }

        return type.Type switch
        {
            PageType.Printed when poor => new(PageCategory.Mixed, s, verdict + ", but read with low confidence"),
            PageType.Printed => new(PageCategory.PrintedText, s, verdict),
            PageType.Table when poor && o.CheckTableReading => new(PageCategory.Mixed, s, verdict + ", but read with low confidence"),
            PageType.Table => new(PageCategory.TableOrComplex, s, verdict),
            PageType.Handwritten => new(PageCategory.Handwritten, s, verdict),
            _ when o.DocumentPhotoLines > 0 && s.Lines >= o.DocumentPhotoLines && s.Confidence >= o.PhotoPrintedConfidence
                => new(PageCategory.PrintedText, s, verdict + ", but read confidently line after line"),
            _ when o.DocumentPhotoLines > 0 && s.Lines >= o.DocumentPhotoLines && s.Confidence >= o.DocumentPhotoConfidence
                => new(PageCategory.DocumentPhoto, s, verdict + ", dense with readable text"),
            _ => new(PageCategory.Photo, s, verdict),
        };
    }

    /// <summary>The signals <see cref="Classify(Page, PageClassifierOptions?)"/> decides on.</summary>
    /// <param name="page">The page.</param>
    /// <param name="options">Thresholds (the low-confidence and wide-line limits).</param>
    public static PageSignals Signals(Page page, PageClassifierOptions? options = null)
    {
        PageClassifierOptions o = options ?? PageClassifierOptions.Default;
        List<Seg> lines = page.Segs;
        bool textLayer = page.Source == "text";
        int n = lines.Count;
        if (n == 0) return new(0, 0, 0, 0, 0, 0, 0, textLayer, page.Type);
        double weighted = 0, weights = 0;
        int low = 0, wide = 0, hw = 0;
        var heights = new double[n];
        for (int i = 0; i < n; i++)
        {
            Seg l = lines[i];
            double w = System.Math.Max(l.Text.Length, 1);
            weighted += l.Conf * w;
            weights += w;
            low += l.Conf < o.LowConfidence ? 1 : 0;
            hw += l.Hw ? 1 : 0;
            wide += page.Width > 0 && l.Box[2] - l.Box[0] > o.WideLine * page.Width ? 1 : 0;
            heights[i] = l.Box[3] - l.Box[1];
        }

        Array.Sort(heights);
        double median = n % 2 == 1 ? heights[n / 2] : (heights[n / 2 - 1] + heights[n / 2]) / 2;
        int inTables = page.Blocks.Where(b => b.Label is "table" or "form").Sum(b => b.Segs.Count);
        int tables = page.Blocks.Count(b => b.Label == "table" && !string.IsNullOrEmpty(b.Html)
                                            && Markdown.PageMarkdown.ParseTable(b.Html) is { Columns: >= 2, OwnRows: >= 2 });
        return new(
            n,
            weighted / weights,
            (double)low / n,
            System.Math.Min(1.0, (double)inTables / n),
            tables,
            page.Height > 0 ? median / page.Height : 0,
            (double)wide / n,
            textLayer,
            page.Type,
            (double)hw / n);
    }
}
