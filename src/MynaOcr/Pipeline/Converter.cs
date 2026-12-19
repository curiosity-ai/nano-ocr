using SlaNetReader = MynaOcr.Tables.SlaNet;
using System.Diagnostics;
using MynaOcr.Core;
using MynaOcr.Imaging;
using MynaOcr.Pipeline;
using MynaOcr.Onnx;

namespace MynaOcr;

/// <summary>
/// Port of <c>pipeline.py: Converter</c>: converts PDFs and images with the models in one folder.
/// <code>
/// var conv = new Converter("myna_models", threads: 4);
/// foreach (var (index, page) in conv.Convert("paper.pdf")) Console.WriteLine(page.Html);
/// </code>
/// Required models: det.onnx and a recognizer (the routed per-script set, or rec.onnx + meta.json). Optional, each
/// enabling its stage: refine.onnx, orient.onnx, wordgraph (multi-task), tab.onnx, order.onnx, glyphtree, the formula
/// models (formdet / mathenc / mathdec + mathv1.json), shrike.json (strike / underline marks).
/// <para>Every option has its default (Python's environment variables are constants here). A Converter is not
/// thread-safe; use one per thread. pdfium is re-initialised for each PDF that is opened while no other is open, so a
/// page reads the same whatever was read before it.</para>
/// </summary>
public sealed partial class Converter
{
    private static int _openDocs;   // _OPEN_DOCS
    private static readonly Lock OpenLock = new();

    private readonly ModelProvider _models;
    private readonly int _threads;
    private readonly CropState _crop = new();   // crop.py's module state (FORCE_FLIP, CAND_LOG)
    private bool _pageMathy;                     // mathread.PAGE_MATHY
    private InlineState? _inl;                   // self._inl
    private bool _mirrored;                      // self._mirrored
    private (double W, double H) _pageSize;      // pdfpage.PAGE_SIZES for the page just loaded
    private (float[][] Hr, float[][] Vr, double Unit)? _frameRules;   // the frame's ruling lines (MynaOcrOptions.TableQuality)
    private global::MynaOcr.Tables.PageTableEvidence? _frameTables;                      // the frame's page-level table signals (the same)
    private GrayImage? _lastImage;               // the PDF page just rendered (MynaOcrOptions.KeepImages)

    /// <summary><c>Converter(models, threads)</c>: Python's reading (<see cref="MynaOcrOptions.Reference"/>).
    /// <paramref name="provider"/>: where models come from (null: this library's ONNX interpreter); <paramref name="threads"/>:
    /// kernel threads per page (0: all cores).</summary>
    public Converter(string models, int threads = 1, ModelProvider? provider = null)
        : this(models, new MynaOcrOptions { Threads = threads, Provider = provider, Reference = true })
    {
    }

    /// <summary>A converter with <paramref name="options"/> (the model folder from <see cref="MynaOcrOptions.ModelDir"/>,
    /// else the <c>MynaOCR.Models</c> package; see <see cref="ModelLocator"/>).</summary>
    public Converter(MynaOcrOptions options)
        : this(ModelLocator.Resolve(options), options)
    {
    }

    /// <summary>A converter over the model folder <paramref name="models"/> with <paramref name="options"/> (its
    /// <see cref="MynaOcrOptions.ModelDir"/> is ignored).</summary>
    public Converter(string models, MynaOcrOptions options)
    {
        Options = options;
        ModelDir = models;
        _models = options.Provider ?? new ModelProvider();
        _threads = options.Threads;
        bool math = options.Math;
        string M(string f) => Path.Combine(models, f);
        if (File.Exists(M("inl_gate.npz"))) InlGate = MathRules.InlGate.Load(M("inl_gate.npz"));
        Det = new Detector(M("det.onnx"), _models);
        ReadingTuning tuning = options.EffectiveTuning;
        if (Route.HasRouting(models, _models)) Routed = new RoutedRecognizer(_models, models) { Tuning = tuning };
        else Plain = new Recognizer(_models, M("rec.onnx"), M("meta.json")) { BatchLines = tuning.RecognizerBatch, BatchWidth = tuning.RecognizerBatchWidth };
        // the L lexicon's word set for hyphen decisions (render.VOCAB)
        if (MainRec.Lex is { } lex && lex.Set.Count > 0) Render.Vocab = lex.Set;
        RecHi = Routed?.Hi ?? 0;
        if (_models.Exists(M("refine.onnx"))) Refine = new Refiner(M("refine.onnx"), _models);
        if (_models.Exists(M("orient.onnx"))) Onet = _models.Open(M("orient.onnx"));
        if (_models.Exists(M("tab.onnx"))) Tables = new TableReader(_models, M("tab.onnx"));
        if (_models.Exists(M("order.onnx"))) Order = new OrderNet(_models, M("order.onnx"));
        if (_models.ModelExists(M("wordgraph.onnx"))) Structure = new Structure(_models, M("wordgraph.onnx"), Tables);
        if (Structure is not null && _models.ModelExists(M("wordgraph_zh.onnx"))) StructureZh = new Structure(_models, M("wordgraph_zh.onnx"), Tables);
        if (_models.Exists(M("wordgraph_zhtab.onnx"))) StructureZhTab = new Structure(_models, M("wordgraph_zhtab.onnx"), Tables);
        // Options.Math off: the formula models are not loaded, which is the Python pipeline with them absent
        if (math && _models.ModelExists(M("glyphtree.onnx"))) Math = new MathReader(_models, M("glyphtree.onnx"), M("glyphtree.json"));
        // mathscan (mathdet.onnx) is not in the released folder: not ported
        if (math && new[] { "formdet.onnx", "mathenc.onnx", "mathdec.onnx" }.All(f => _models.Exists(M(f))) && File.Exists(M("mathv1.json")))
            MathV1 = new MathV1(_models, models);
        if (options.SlaNet) TableStructure = LoadSlaNet(options, models);
        if (options.ClassifyPages) PageType = Routing.PageTypeModel.Load(_models, models);
        if (File.Exists(M("shrike.json"))) Marks = ShrikeDetect.LoadModel(M("shrike.json"));
    }

    /// <summary>The options this converter was built with.</summary>
    public MynaOcrOptions Options { get; }

    /// <summary>The model folder in use.</summary>
    public string ModelDir { get; }

    /// <summary>NanoOCR's page-type model, when <see cref="MynaOcrOptions.ClassifyPages"/> is on.</summary>
    public Routing.PageTypeModel? PageType { get; }

    /// <summary>SLANet_plus, when <see cref="MynaOcrOptions.SlaNet"/> is on.</summary>
    public SlaNetReader? TableStructure { get; }

    private SlaNetReader LoadSlaNet(MynaOcrOptions options, string models)
    {
        string path = options.SlaNetModel ?? Path.Combine(models, SlaNetReader.FileName);
        if (_models.Exists(path)) return new SlaNetReader(_models, path);
        if (options.SlaNetModel is null && ModelLocator.EmbeddedStream(SlaNetReader.FileName) is { } s)
        {
            using (s) return SlaNetReader.Load(s);
        }

        throw new FileNotFoundException($"MynaOcrOptions.SlaNet: no {SlaNetReader.FileName} at {path}, and the MynaOCR.Models package " +
                                        "(which embeds it) is not referenced; set MynaOcrOptions.SlaNetModel", path);
    }

    public Detector Det { get; }
    public RoutedRecognizer? Routed { get; }
    public Recognizer? Plain { get; }
    public Recognizer MainRec => Routed?.Main ?? Plain!;
    public int RecHi { get; }
    public Refiner? Refine { get; }
    public IModelSession? Onet { get; }
    public TableReader? Tables { get; }
    public OrderNet? Order { get; }
    public Structure? Structure { get; }
    public Structure? StructureZh { get; }
    public Structure? StructureZhTab { get; }
    public MathReader? Math { get; }
    public MathV1? MathV1 { get; }
    public ShrikeModel? Marks { get; }
    public MathRules.InlGate? InlGate { get; }

    /// <summary>
    /// <c>convert(path, max_pages)</c>: (index, Page) for each page of a PDF or a multi-page TIFF (the first
    /// <paramref name="maxPages"/> when &gt; 0), or (0, Page) for another image file. PDF or image is decided by the
    /// file's bytes; a file that is neither throws <see cref="InputException"/>.
    /// </summary>
    public IEnumerable<(int Index, Page Page)> Convert(string path, int maxPages = 0)
    {
        if (PipelineOps.IsPdf(path))
        {
            foreach (var r in ConvertPdf(path, maxPages)) yield return r;
            yield break;
        }

        double dpi = ImageReader.ImageDpi(path);
        List<GrayImage> frames = ImageReader.TiffFrames(path) ?? [ImageReader.ReadImage(path)];
        int n = maxPages > 0 ? System.Math.Min(maxPages, frames.Count) : frames.Count;
        for (int i = 0; i < n; i++)
        {
            Page page;
            using (Parallelism.Use(_threads > 0 ? _threads : Environment.ProcessorCount))
            {
                page = PageFromImage(frames[i]);
                page.Dpi = dpi;
                if (Options.KeepImages) page.Image = frames[i];
                if (Marks is not null) RunMarks(path, i, page, false);
            }

            yield return (i, page);
        }
    }

    private IEnumerable<(int Index, Page Page)> ConvertPdf(string path, int maxPages)
    {
        Pdf.PdfDocument pdf;
        lock (OpenLock)
        {
            pdf = Pdf.PdfDocument.Open(path, freshLibrary: _openDocs == 0);
            _openDocs++;
        }

        try
        {
            int n = pdf.PageCount;
            if (maxPages > 0) n = System.Math.Min(n, maxPages);
            for (int i = 0; i < n; i++)
            {
                Page page;
                using (Parallelism.Use(_threads > 0 ? _threads : Environment.ProcessorCount))
                {
                    page = PageFromPdf(pdf, i);
                    if (Options.KeepImages) page.Image = _lastImage;
                    _lastImage = null;
                    var (wPt, hPt) = _pageSize;
                    page.Dpi = 72.0 * System.Math.Max(page.Width, page.Height) / System.Math.Max(System.Math.Max(wPt, hPt), 1e-6);
                    if (Marks is not null) RunMarks(path, i, page, true);
                }

                yield return (i, page);
            }
        }
        finally
        {
            lock (OpenLock)
            {
                pdf.Dispose();
                _openDocs--;
            }
        }
    }

    /// <summary>Convert one page image already in memory (gray uint8), as an image file's page is read.</summary>
    public Page ConvertImage(GrayImage gray, double dpi = 0)
    {
        using var _ = Parallelism.Use(_threads > 0 ? _threads : Environment.ProcessorCount);
        Page page = PageFromImage(gray);
        page.Dpi = dpi;
        if (Options.KeepImages) page.Image = gray;
        return page;
    }

    private static double Ms(long t0) => Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

    // ----------------------------------------------------------------- marks

    /// <summary>
    /// <c>_marks</c>: struck-through and underlined words wrapped in &lt;s&gt; / &lt;u&gt; in the page HTML (text-layer
    /// pages of PDFs only: the scan path is off by default). A failure leaves the page unmarked.
    /// </summary>
    private void RunMarks(string src, int index, Page page, bool pdf)
    {
        long t0 = Stopwatch.GetTimestamp();
        try
        {
            double k = 72.0 / (page.Dpi >= 30 ? page.Dpi : 200.0);
            List<ShrikeSpan> spans = [];
            if (pdf && page.Source != "ocr")
            {
                // shrike opens the file again (a second document in the same pdfium library), as Python's detect() does
                using var doc = Pdf.PdfDocument.Open(src);
                spans = ShrikeDetect.DetectText(index, ShrikeExtract.ExtractPage(doc, index), Marks!);
            }

            var fb = new List<float[]>();
            foreach (Seg sg in page.Segs) if (sg.Text.Contains('$')) fb.Add(sg.Box);
            foreach (Block bl in page.Blocks) if (bl.Label == "equation") fb.Add(bl.Box);
            var mb = new List<float[]>();
            if (page.MathBoxes is float[][] m && m.Length > 0) mb.AddRange(m);
            mb.AddRange(fb);
            if (spans.Count > 0 && mb.Count > 0)
            {
                double s_ = 1.0 / k;
                var kept = new List<ShrikeSpan>();
                foreach (ShrikeSpan sp in spans)
                {
                    double x0 = sp.Bbox[0] * s_, y0 = sp.Bbox[1] * s_, x1 = sp.Bbox[2] * s_, y1 = sp.Bbox[3] * s_;
                    float fx0 = (float)x0, fy0 = (float)y0, fx1 = (float)x1, fy1 = (float)y1;
                    float best = 0;
                    foreach (float[] b in mb)
                    {
                        float ix = System.Math.Max(System.Math.Min(b[2], fx1) - System.Math.Max(b[0], fx0), 0f);
                        float iy = System.Math.Max(System.Math.Min(b[3], fy1) - System.Math.Max(b[1], fy0), 0f);
                        best = System.Math.Max(best, ix * iy);
                    }

                    if (best < 0.3 * System.Math.Max((x1 - x0) * (y1 - y0), 1e-6)) kept.Add(sp);
                }

                spans = kept;
            }

            page.Marks = [.. spans];
            if (spans.Count > 0)
            {
                var maths = new List<string>();
                string held = PipelineOps.MathSpanRe().Replace(page.Html, mm =>
                {
                    maths.Add(mm.Value);
                    return $"\x00M{maths.Count - 1}\x00";
                });
                page.Html = PipelineOps.HeldRe().Replace(ShrikeApply.MarkHtml(held, spans), mm => maths[int.Parse(mm.Groups[1].Value)]);
            }
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            page.Timings["marks_err"] = 1;
        }

        page.Timings["marks_ms"] = Ms(t0);
    }
}
