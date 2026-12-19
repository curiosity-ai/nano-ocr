namespace MynaOcr.Routing;

// Ported from NanoOCR (curiosity-ai/nano-ocr, Apache-2.0): src/NanoOcr/Routing/PageClassifier.cs. The signals are
// taken from Myna's page (its segments and blocks) instead of NanoOCR's; the thresholds are NanoOCR's, calibrated on
// Myna's readings (the model-based verdict, the default, depends on them only through the low-confidence check).

/// <summary>What kind of page a <see cref="PageClassifier"/> takes a page for.</summary>
public enum PageCategory
{
    /// <summary>Printed text Myna reads confidently: paragraphs, headings, lists, columns.</summary>
    PrintedText,

    /// <summary>Most of the page is text Myna cannot read, written large and in long strokes.</summary>
    Handwritten,

    /// <summary>Printed, but most of its lines sit in tables or forms.</summary>
    TableOrComplex,

    /// <summary>The signals disagree or sit near a threshold; also pages with almost no text.</summary>
    Mixed,

    /// <summary>
    /// A camera photo — a scene, a sign, a receipt or a page photographed rather than scanned. Only
    /// the page-type model calls a page this (<see cref="MynaOcrOptions.ClassifyPages"/>): the
    /// reading alone cannot tell a photo with little text from an almost empty page.
    /// </summary>
    Photo,
}

/// <summary>
/// What a page's Myna reading says about it; every figure is a share or relative to the page,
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
/// <param name="Type">The page-type model's verdict, when the page was classified (<see cref="MynaOcrOptions.ClassifyPages"/>).</param>
public sealed record PageSignals(
    int Lines,
    double Confidence,
    double LowConfidenceShare,
    double TableShare,
    int Tables,
    double LineHeight,
    double WideLineShare,
    bool TextLayer,
    PageTypePrediction? Type = null);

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

    /// <summary>Printed text needs at least this confidence…</summary>
    public double PrintedConfidence { get; init; } = 0.85;

    /// <summary>…and at most this share of unread lines.</summary>
    public double PrintedUnreadShare { get; init; } = 0.35;

    /// <summary>
    /// Decide with the page-type model's verdict when the page carries one (the default); false
    /// uses the reading-based rules alone.
    /// </summary>
    public bool UseModel { get; init; } = true;

    /// <summary>
    /// The page-type model must be at least this sure, or the page is <see cref="PageCategory.Mixed"/>.
    /// Chosen on the held-out pages of <c>tools/pagetype</c>: 0.4 sends 83% of them to the engine of
    /// their class with 6% left to the fallback; 0.6 sends 80% with 23% left over.
    /// </summary>
    public double ModelConfidence { get; init; } = 0.4;
}

/// <summary>
/// Sorts a page into a <see cref="PageCategory"/>: from the page-type model's verdict when the page
/// carries one (<see cref="MynaOcrOptions.ClassifyPages"/>), checked against the reading; from its
/// Myna reading alone otherwise, which costs nothing beyond reading the page.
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
/// NanoOCR calibrated these thresholds on RVL-CDIP with NanoOCR's readings (its <c>PageClassifier</c> documents the
/// figures); they have not been recalibrated on Myna's readings. With the page-type model
/// (<see cref="PageTypeModel"/>, the default whenever the page was classified) the decision is the model's: on NanoOCR's
/// 610 held-out pages (RVL-CDIP scans, IAM handwriting, photos), 83% reach the engine of their class against 43% with the
/// rules alone, every photo is recognised and no handwritten page is called printed (NanoOCR's
/// <c>tools/pagetype/README.md</c>). A classifier of your own can replace this one in <see cref="PageRouter{TOutput}"/>.
/// </para>
/// </remarks>
public static class PageClassifier
{
    /// <summary>Classifies a page from its reading.</summary>
    /// <param name="result">The page's Myna result.</param>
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
    /// The page-type model's verdict, checked against the reading where the reading knows better:
    /// a page that looks printed but that Myna read with low confidence is a degraded scan or an
    /// unusual script, and goes to the fallback like any other page Myna is unsure of.
    /// </summary>
    private static PageClassification FromModel(PageSignals s, PageTypePrediction type, PageClassifierOptions o)
    {
        string verdict = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"page-type model: {type.Type.ToString().ToLowerInvariant()} ({type.Confidence:0.00})");
        if (type.Confidence < o.ModelConfidence)
        {
            return new(PageCategory.Mixed, s, verdict + ", unsure");
        }

        return type.Type switch
        {
            PageType.Printed when s.Lines >= o.MinLines && (s.Confidence < o.PrintedConfidence || s.LowConfidenceShare >= o.PrintedUnreadShare)
                => new(PageCategory.Mixed, s, verdict + ", but read with low confidence"),
            PageType.Printed => new(PageCategory.PrintedText, s, verdict),
            PageType.Table => new(PageCategory.TableOrComplex, s, verdict),
            PageType.Handwritten => new(PageCategory.Handwritten, s, verdict),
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
        int low = 0, wide = 0;
        var heights = new double[n];
        for (int i = 0; i < n; i++)
        {
            Seg l = lines[i];
            double w = System.Math.Max(l.Text.Length, 1);
            weighted += l.Conf * w;
            weights += w;
            low += l.Conf < o.LowConfidence ? 1 : 0;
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
            page.Type);
    }
}
