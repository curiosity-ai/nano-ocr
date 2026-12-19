namespace MynaOcr;

/// <summary>
/// The settings where this library departs from the Python pipeline to read faster. <see cref="Python"/> is the Python
/// pipeline's reading (<see cref="MynaOcrOptions.Reference"/> selects it); <see cref="Default"/> is what
/// <see cref="MynaOcrOptions"/> uses otherwise. Each departure was measured for speed and accuracy on the bench pages,
/// an OmniDocBench sample and a held-out sample (README, <i>Speed</i>).
/// </summary>
public sealed record ReadingTuning
{
    /// <summary>The Python pipeline's settings: every page reads exactly as <c>myna_ocr</c> reads it.</summary>
    public static ReadingTuning Python { get; } = new();

    /// <summary>The library's defaults: the handwriting reader only on pages that read like handwriting
    /// (<see cref="HandwritingPageShare"/> 0.5), and the expert router only when it is needed.</summary>
    public static ReadingTuning Default { get; } = new() { HandwritingPageShare = 0.5, LazyExpertRouter = true };

    /// <summary><c>recognize.BATCH</c>: lines per recognizer call (Python: 8).</summary>
    public int RecognizerBatch { get; init; } = Recognize.Batch;

    /// <summary><c>recognize.BATCH_PIXELS / 32</c>: padded width per recognizer call, summed over its lines (Python: 1200).</summary>
    public int RecognizerBatchWidth { get; init; } = Recognize.BatchPixels / 32;

    /// <summary><c>route.HW_CONF</c>: L lines read below this mean confidence are read again by the handwriting reader
    /// (Python: 0.995).</summary>
    public double HandwritingConfidence { get; init; } = Route.HwConf;

    /// <summary><c>route.HW_LEXSKIP</c>: &gt; 0 skips the handwriting reader for an L line read at this confidence or more
    /// whose words of three letters or more are all in L's lexicon (Python: 0, off).</summary>
    public double HandwritingLexiconSkip { get; init; }

    /// <summary>
    /// Not in Python: &gt; 0 runs the handwriting reader only on calls (a page's lines) where at least this share of the L
    /// lines (with two letters or digits or more) read below <see cref="HandwritingPageConfidence"/>: handwriting pages
    /// read that way and print does not (0: always, Python's behaviour).
    /// </summary>
    public double HandwritingPageShare { get; init; }

    /// <summary>The confidence below which an L line counts towards <see cref="HandwritingPageShare"/>.</summary>
    public double HandwritingPageConfidence { get; init; } = 0.9;

    /// <summary>
    /// Not in Python, output unchanged: run the expert router (<c>router6.onnx</c>, which picks among the W experts) only
    /// when a line of the call is first read as W, instead of on every line of every call (Python: off). Its
    /// probabilities are those of the same crops either way; pages without W lines skip it.
    /// </summary>
    public bool LazyExpertRouter { get; init; }

    /// <summary>
    /// The formula detector runs on a scanned page (or image area) whose OCR lines hold at least this many math cue
    /// characters (<c>=</c>, <c>±</c>, <c>√</c>, Greek letters, ...; Python: 1, any).
    /// </summary>
    public int MathCues { get; init; } = 1;

    /// <summary>Whether this is Python's reading.</summary>
    public bool IsPython => this == Python;
}
