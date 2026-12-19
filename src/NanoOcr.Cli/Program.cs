using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using NanoOcr.Imaging;
using NanoOcr.Markdown;
using NanoOcr.Routing;

namespace NanoOcr.Cli;

/// <summary>
/// Port of <c>myna_ocr/cli.py</c> (<c>nano-ocr</c>): read PDFs and images; write HTML, JSON with boxes, overlay images
/// and a searchable PDF.
/// <code>
/// nano-ocr INPUT [INPUT ...] [--models DIR] [--out DIR] [--json] [--html] [--md] [--overlay] [--pdf] [--pages N] [--threads 4] [--dpi 300]
/// nano-ocr classify INPUT [INPUT ...] [--models DIR] [--no-model]
/// nano-ocr download [--models DIR]
/// </code>
/// With none of --json / --html / --md / --overlay / --pdf given, all five are written: OUT/&lt;name&gt;.json,
/// OUT/&lt;name&gt;.html, OUT/&lt;name&gt;.md, OUT/&lt;name&gt;.p&lt;k&gt;.png, OUT/&lt;name&gt;.searchable.pdf (the .md is not
/// Python's; the other four are byte-identical to Python's CLI on every page the sideways fallback leaves alone, which is
/// every page of the test corpus; --no-sideways gives Python's reading everywhere). Inputs that share a file name
/// get a numeric suffix (&lt;name&gt;-2, ...). An input that cannot be read is reported and skipped; the exit code is then 1.
/// </summary>
internal static class Program
{
    private const string Usage =
        "usage: nano-ocr [-h] [--models MODELS] [--out OUT] [--json] [--html] [--md] [--overlay] [--pdf] [--format {md,html,json}]\n" +
        "                [--pages PAGES] [--threads THREADS] [--dpi DPI] [--no-math] [--keep-furniture] [--plain] [--merge-tables]\n" +
        "                [--title-levels] [--no-doc-title] [--classify] [--no-sideways] [--slanet] [--slanet-model F] [--tables] inputs [inputs ...]\n" +
        "       nano-ocr classify [--models DIR] [--no-model] [--pages N] [--threads N] inputs [inputs ...]\n" +
        "       nano-ocr bench [--models DIR] [--threads N] [--runs R] [--no-math] [--classify] [--no-sideways] [--slanet] inputs [inputs ...]\n" +
        "       nano-ocr download [--models DIR]";

    private const string Help = Usage + @"

Convert PDFs and images to HTML, JSON with boxes, overlay images and searchable PDFs.

positional arguments:
  inputs             PDF or image files (the type is read from the file's bytes)

options:
  -h, --help         show this help message and exit
  --models MODELS    folder with the models (det.onnx, recognizer, ...); default: the models embedded in the
                     NanoOCR.Models package (this tool carries them)
  --model-dir DIR    the same as --models
  --out OUT          output folder (created if missing; default: the current folder)
  --json             write <name>.json: blocks, lines and words with boxes
  --html             write <name>.html: the reading-order HTML
  --md               write <name>.md: PaddleOCR-style markdown (the same text as the HTML)
  --format FMT       md, html or json: the same as --md, --html, --json (repeatable)
  --overlay          write <name>.p<k>.png: each page with its blocks and lines drawn
  --pdf              write <name>.searchable.pdf: page images with invisible text
  --pages PAGES      first N pages only (0: all)
  --threads THREADS  CPU threads (default 4)
  --dpi DPI          resolution of image inputs that declare none, for the point sizes in JSON and the searchable PDF
                     (default 200; PDFs always use their real size)

options that are not Python's:
  --no-math          do not read formulas (the page as Python reads it without formdet / mathenc / mathdec / glyphtree)
  --keep-furniture   keep page headers, footers and page numbers in the markdown
  --plain            PaddleOCR's plain markdown: unstyled tables, captions as text
  --merge-tables     rejoin tables split by a page break (markdown)
  --title-levels     heading depths from the whole document (markdown)
  --no-doc-title     do not take the opening heading for the document title (markdown)
  --classify         classify each page (printed / table / handwritten / photo) and print the verdict
  --no-sideways      do not read a large inked region the upright reading left empty again turned a quarter turn
                     (the sideways fallback is on by default; off, every output equals Python's)
  --slanet           table structure from PaddleOCR's SLANet_plus, cells filled with NanoOCR's text (off by default)
  --slanet-model F   the converted slanet_plus.onnx (default: the model folder's, else the NanoOCR.Models package's)
  --tables           write <name>.tables.json: each table's quality signals and whether PaddleOCR-VL should re-read
                     it (TableEscalation; with --classify the page-type probabilities are among the signals)
  --reference        read exactly as the Python pipeline reads (the library's speed settings off)
  --tune NAME=VALUE  one speed setting (batch, batch-width, hw-conf, hw-lexskip; see ReadingTuning)
  --sequential       read the inputs one page at a time with every thread on the page (by default several pages are
                     read at once, a thread each; the outputs are the same)

classify: per page, the category a PageRouter routes on and the page-type model's probabilities.

download: fetch the released model folder (Hugging Face greasebird/myna-ocr) into --models (default: myna_models).";

    private sealed class Options
    {
        public List<string> Inputs { get; } = [];
        public string? Models;
        public string Out = ".";
        public bool Json, Html, Md, Overlay, Pdf;
        public bool NoMath, KeepFurniture, Classify, NoSideways, SlaNet, Sequential, Reference, Tables;
        public string? SlaNetModel;
        public ReadingTuning Tuning = ReadingTuning.Default;
        public MarkdownOptions Markdown = MarkdownOptions.Default;
        public int Pages;
        public int Threads = 4;
        public double Dpi;
    }

    private static int Error(string msg)
    {
        Console.Error.WriteLine(Usage);
        Console.Error.WriteLine($"nano-ocr: error: {msg}");
        return 2;
    }

    private static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "download") return Download(args[1..]);
        if (args.Length > 0 && args[0] == "bench") return Bench(args[1..]);
        if (args.Length > 0 && args[0] == "classify") return ClassifyCommand(args[1..]);
        var a = new Options();
        for (int i = 0; i < args.Length; i++)
        {
            string s = args[i];
            string? Next() => i + 1 < args.Length ? args[++i] : null;
            switch (s)
            {
                case "-h" or "--help":
                    Console.WriteLine(Help);
                    return 0;
                case "--json": a.Json = true; break;
                case "--html": a.Html = true; break;
                case "--overlay": a.Overlay = true; break;
                case "--pdf": a.Pdf = true; break;
                case "--md": a.Md = true; break;
                case "--format":
                    switch (Next())
                    {
                        case "md" or "markdown": a.Md = true; break;
                        case "html": a.Html = true; break;
                        case "json": a.Json = true; break;
                        default: return Error("argument --format: expected md, html or json");
                    }

                    break;
                case "--no-math": a.NoMath = true; break;
                case "--keep-furniture": a.KeepFurniture = true; break;
                case "--plain": a.Markdown = a.Markdown with { Pretty = false }; break;
                case "--merge-tables": a.Markdown = a.Markdown with { MergeTables = true }; break;
                case "--title-levels": a.Markdown = a.Markdown with { TitleLevels = true }; break;
                case "--no-doc-title": a.Markdown = a.Markdown with { DocTitle = false }; break;
                case "--classify": a.Classify = true; break;
                case "--no-sideways": a.NoSideways = true; break;
                case "--slanet": a.SlaNet = true; break;
                case "--tables": a.Tables = true; break;
                case "--slanet-model": a.SlaNetModel = Next(); a.SlaNet = true; if (a.SlaNetModel is null) return Error("argument --slanet-model: expected one argument"); break;
                case "--sequential": a.Sequential = true; break;
                case "--reference": a.Reference = true; break;
                case "--tune":
                    if (Tune(a.Tuning, Next()) is not { } tn) return Error("argument --tune: expected NAME=VALUE (batch, batch-width, hw-conf, hw-lexskip)");
                    a.Tuning = tn;
                    break;
                case "--models" or "--model-dir": a.Models = Next() ?? (string?)null; if (a.Models is null) return Error($"argument {s}: expected one argument"); break;
                case "--out": a.Out = Next() ?? ""; if (a.Out.Length == 0) return Error("argument --out: expected one argument"); break;
                case "--pages":
                    if (!int.TryParse(Next(), NumberStyles.Integer, CultureInfo.InvariantCulture, out a.Pages)) return Error("argument --pages: invalid int value");
                    break;
                case "--threads":
                    if (!int.TryParse(Next(), NumberStyles.Integer, CultureInfo.InvariantCulture, out a.Threads)) return Error("argument --threads: invalid int value");
                    break;
                case "--dpi":
                    if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out a.Dpi)) return Error("argument --dpi: invalid float value");
                    break;
                default:
                    if (s.StartsWith("--", StringComparison.Ordinal)) return Error($"unrecognized arguments: {s}");
                    a.Inputs.Add(s);
                    break;
            }
        }

        if (a.Inputs.Count == 0) return Error("the following arguments are required: inputs");
        if (a.Pages < 0 || a.Dpi < 0 || a.Threads < 1) return Error("--pages and --dpi must be >= 0 and --threads >= 1");
        if (a.Models is not null && !File.Exists(Path.Combine(a.Models, "det.onnx"))) return Error($"--models {a.Models}: not a model folder (no det.onnx)");
        if (!(a.Json || a.Html || a.Md || a.Overlay || a.Pdf)) a.Json = a.Html = a.Md = a.Overlay = a.Pdf = true;
        NanoOCR ocr;
        try
        {
            ocr = new NanoOCR(new NanoOcrOptions
            {
                ModelDir = a.Models, Threads = a.Threads, Math = !a.NoMath, ClassifyPages = a.Classify, SidewaysFallback = !a.NoSideways, SlaNet = a.SlaNet, SlaNetModel = a.SlaNetModel,
                TableQuality = a.Tables, Markdown = a.Markdown, KeepFurniture = a.KeepFurniture, Reference = a.Reference, Tuning = a.Tuning,
            });
        }
        catch (InvalidOperationException e)
        {
            return Error(e.Message);
        }

        Directory.CreateDirectory(a.Out);
        int failed = 0;
        var used = new Dictionary<string, int>();
        string NameOf(string path)
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            used[stem] = used.GetValueOrDefault(stem) + 1;
            return used[stem] == 1 ? stem : $"{stem}-{used[stem]}";
        }

        void Fail(string path, Exception e)
        {
            failed++;
            string msg = string.IsNullOrEmpty(e.Message) ? e.GetType().Name : e.Message;
            Console.Error.WriteLine(msg.Contains(path, StringComparison.Ordinal) ? msg : $"{path}: {msg}");
        }

        long t0 = Stopwatch.GetTimestamp();
        if (a.Sequential || a.Inputs.Count == 1)
        {
            foreach (string path in a.Inputs)
            {
                string name = NameOf(path);
                try
                {
                    t0 = Stopwatch.GetTimestamp();
                    int n = WriteOne([.. ocr.Convert(path, a.Pages)], path, a, name);
                    Console.Error.WriteLine($"{path}: {n} pages -> {a.Out} ({Stopwatch.GetElapsedTime(t0).TotalSeconds:F1} s)");
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    Fail(path, e);
                }
            }
        }
        else
        {
            foreach (var (path, pages, err) in ocr.ConvertMany(a.Inputs, a.Pages))
            {
                string name = NameOf(path);
                try
                {
                    if (err is not null) throw err;
                    int n = WriteOne([.. pages!], path, a, name);
                    Console.Error.WriteLine($"{path}: {n} pages -> {a.Out} ({Stopwatch.GetElapsedTime(t0).TotalSeconds:F1} s)");
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    Fail(path, e);
                }
            }
        }

        if (failed > 0) Console.Error.WriteLine($"{failed} of {a.Inputs.Count} inputs failed");
        return failed > 0 ? 1 : 0;
    }

    /// <summary>
    /// <c>--tables</c>: per page, the table-quality signals and the escalation decision (<see cref="TableEscalation"/>):
    /// each table's HTML, box, features and risk, and the page's features and missed-table risk.
    /// </summary>
    private static string TablesJson(List<OcrPage> pages)
    {
        static PyDict Named(IReadOnlyList<string> names, double[] v)
        {
            var d = new PyDict();
            for (int k = 0; k < names.Count; k++) d.Add(names[k], v[k]);
            return d;
        }

        var o = new List<object?>();
        foreach (OcrPage p in pages)
        {
            TableEscalationDecision dec = TableEscalation.Decide(p);
            o.Add(new PyDict
            {
                { "page", p.Index },
                { "width", p.Page.Width },
                { "height", p.Page.Height },
                { "escalate", dec.Escalate },
                { "missed_table_risk", dec.MissedTableRisk },
                { "reason", dec.Reason },
                { "features", Named(TableEscalation.PageFeatureNames, TableEscalation.PageFeatures(p.Page)) },
                { "tables", dec.Tables.Select(t => (object?)new PyDict
                    {
                        { "block", t.Block },
                        { "box", t.Box.Select(v => (object?)(double)v).ToList() },
                        { "real", t.Real },
                        { "wrong", t.Wrong },
                        { "risk", t.Risk },
                        { "html", t.Html },
                        { "features", Named(TableEscalation.FeatureNames, TableEscalation.Features(t.Evidence)) },
                    }).ToList() },
            });
        }

        return PyJson.Dumps(o, 1);
    }

    /// <summary><c>_convert_one</c>: write one converted input's outputs as OUT/&lt;name&gt;.*; returns the number of pages.</summary>
    private static int WriteOne(List<OcrPage> ocrPages, string path, Options a, string name)
    {
        List<Page> pages = [.. ocrPages.Select(p => p.Page)];
        foreach (Page p in pages)   // an image that declares no resolution: --dpi
            if (p.Dpi == 0 && a.Dpi != 0) p.Dpi = a.Dpi;
        if (a.Classify)
            foreach (OcrPage p in ocrPages)
            {
                PageClassification c = PageClassifier.Classify(p);
                Console.Error.WriteLine($"{path}: page {p.Index + 1}: {c.Category} ({c.Reason})");
            }

        var utf8 = new UTF8Encoding(false);
        if (a.Json) File.WriteAllText(Path.Combine(a.Out, $"{name}.json"), Export.DocumentJson(path, pages), utf8);
        if (a.Html) File.WriteAllText(Path.Combine(a.Out, $"{name}.html"), Export.DocumentHtml(pages), utf8);
        if (a.Md) File.WriteAllText(Path.Combine(a.Out, $"{name}.md"), NanoOCR.MarkdownText(ocrPages) + "\n", utf8);
        if (a.Tables) File.WriteAllText(Path.Combine(a.Out, $"{name}.tables.json"), TablesJson(ocrPages), utf8);
        if (a.Overlay || a.Pdf)
        {
            foreach (string old in Directory.EnumerateFiles(a.Out, $"{name}.p*.png"))   // overlays of an earlier run with more pages
            {
                string f = Path.GetFileName(old);
                string mid = f[(name.Length + 2)..^4];
                if (mid.Length > 0 && mid.All(char.IsAsciiDigit)) File.Delete(old);
            }

            SearchablePdf? w = a.Pdf ? new SearchablePdf() : null;
            int k = 0;
            foreach (GrayImage g in PageImages(path, PipelineOps.Dpi, a.Pages))
            {
                if (k >= pages.Count) break;
                Page p = pages[k];
                if (a.Overlay) File.WriteAllBytes(Path.Combine(a.Out, $"{name}.p{k + 1}.png"), Png.EncodeRgb(Export.Overlay(p, g)));
                w?.Add(g, p);
                k++;
            }

            w?.Save(Path.Combine(a.Out, $"{name}.searchable.pdf"));
        }

        return pages.Count;
    }

    /// <summary>
    /// <c>_page_images</c>: the pages as gray images, one at a time, the first n (0: all). PDF pages are rendered as the
    /// pipeline renders them (dpi, capped at MAX_PIXELS, annotations drawn); images are read as the pipeline reads them.
    /// </summary>
    private static IEnumerable<GrayImage> PageImages(string path, double dpi, int n)
    {
        if (PipelineOps.IsPdf(path))
        {
            using var pdf = Pdf.PdfDocument.Open(path);
            int count = n > 0 ? Math.Min(n, pdf.PageCount) : pdf.PageCount;
            for (int i = 0; i < count; i++)
            {
                GrayImage g;
                using (Pdf.PdfPage page = pdf.GetPage(i))
                {
                    double wPt = page.Width, hPt = page.Height;
                    double scale = Math.Min(dpi / 72.0, Math.Sqrt(PdfPage.MaxPixels / Math.Max(wPt * hPt, 1.0)));
                    g = page.Render(scale);
                }

                yield return g;
            }

            yield break;
        }

        List<GrayImage> frames = ImageReader.TiffFrames(path) ?? [ImageReader.ReadImage(path)];
        foreach (GrayImage g in n > 0 ? frames.Take(n) : frames) yield return g;
    }

    // ----------------------------------------------------------------- classify

    /// <summary>
    /// <c>nano-ocr classify FILES [--models DIR] [--no-model] [--pages N] [--threads N]</c>: each page's
    /// <see cref="PageCategory"/> and the signals behind it, one tab-separated line per page (PicoOCR's <c>classify</c>).
    /// </summary>
    private static int ClassifyCommand(string[] args)
    {
        string? models = null;
        int threads = 4, pages = 0;
        bool model = true;
        var files = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--models" or "--model-dir": models = args[++i]; break;
                case "--threads": threads = int.Parse(args[++i], CultureInfo.InvariantCulture); break;
                case "--pages": pages = int.Parse(args[++i], CultureInfo.InvariantCulture); break;
                case "--no-model": model = false; break;
                default:
                    if (args[i].StartsWith("--", StringComparison.Ordinal)) return Error($"classify: unrecognized arguments: {args[i]}");
                    files.Add(args[i]);
                    break;
            }
        }

        if (files.Count == 0) return Error("classify: inputs are required");
        var ocr = new NanoOCR(new NanoOcrOptions { ModelDir = models, Threads = threads, ClassifyPages = model });
        Console.WriteLine("file\tpage\tcategory\tp_printed\tp_table\tp_handwritten\tp_photo\tconfidence\tunread\ttables\ttable_count\tline_height\twide\tlines\thw\treason");
        int failed = 0;
        foreach (string f in files)
        {
            try
            {
                foreach (OcrPage r in ocr.Convert(f, pages))
                {
                    PageClassification c = PageClassifier.Classify(r);
                    PageSignals s = c.Signals;
                    string p = s.Type is { } t ? string.Join("\t", t.Probabilities.Select(v => v.ToString("0.000", CultureInfo.InvariantCulture))) : "\t\t\t";
                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"{f}\t{r.Index + 1}\t{c.Category}\t{p}\t{s.Confidence:0.000}\t{s.LowConfidenceShare:0.000}\t{s.TableShare:0.000}\t{s.Tables}\t{s.LineHeight:0.0000}\t{s.WideLineShare:0.000}\t{s.Lines}\t{s.HandwritingShare:0.000}\t{c.Reason}"));
                }
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                failed++;
                Console.Error.WriteLine($"{f}: {e.Message}");
            }
        }

        return failed > 0 ? 1 : 0;
    }

    // ----------------------------------------------------------------- bench

    /// <summary>
    /// <c>nano-ocr bench FILES [--models DIR] [--threads N] [--runs R] [--no-math] [--classify] [--no-sideways]</c>: one untimed pass over the files (JIT, pools),
    /// then R timed passes; per file the best wall time, and the stage timings (page.timings) summed over the last pass.
    /// </summary>
    private static int Bench(string[] args)
    {
        string? models = null;
        int threads = 1, runs = 3;
        bool math = true, classify = false, sideways = true, slanet = false, many = false, reference = false;
        string? slanetModel = null;
        ReadingTuning tuning = ReadingTuning.Default;
        var files = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--models" or "--model-dir": models = args[++i]; break;
                case "--threads": threads = int.Parse(args[++i], CultureInfo.InvariantCulture); break;
                case "--runs": runs = int.Parse(args[++i], CultureInfo.InvariantCulture); break;
                case "--no-math": math = false; break;
                case "--classify": classify = true; break;
                case "--no-sideways": sideways = false; break;
                case "--slanet": slanet = true; break;
                case "--slanet-model": slanetModel = args[++i]; slanet = true; break;
                case "--many": many = true; break;
                case "--reference": reference = true; break;
                case "--tune": tuning = Tune(tuning, args[++i]) ?? throw new ArgumentException("--tune NAME=VALUE"); break;
                default: files.Add(args[i]); break;
            }
        }

        if (files.Count == 0) return Error("bench: FILES are required");
        var ocr = new NanoOCR(new NanoOcrOptions { ModelDir = models, Threads = threads, Math = math, ClassifyPages = classify, SidewaysFallback = sideways, SlaNet = slanet, SlaNetModel = slanetModel, Reference = reference, Tuning = tuning });
        if (many)
        {
            // throughput: all files through ConvertMany (pages read concurrently), best of R after an untimed pass
            int np = 0;
            foreach (var (_, ps, err) in ocr.ConvertMany(files)) np += ps?.Count ?? throw err!;
            double bestMs = double.MaxValue;
            var all = new List<double>();
            for (int r = 0; r < runs; r++)
            {
                long t0 = Stopwatch.GetTimestamp();
                foreach (var (_, ps, err) in ocr.ConvertMany(files)) _ = ps ?? throw err!;
                double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                all.Add(ms);
                bestMs = Math.Min(bestMs, ms);
            }

            Console.WriteLine($"many: {np} pages, best {bestMs:F0} ms = {bestMs / np:F1} ms/page; runs {string.Join(" ", all.Select(v => (v / np).ToString("F1", CultureInfo.InvariantCulture)))} ms/page");
            return 0;
        }

        var conv = ocr.Converter;
        foreach (string f in files) foreach (var _ in conv.Convert(f)) { }
        var best = files.ToDictionary(f => f, _ => double.MaxValue);
        var stages = new SortedDictionary<string, double>(StringComparer.Ordinal);
        for (int r = 0; r < runs; r++)
        {
            foreach (string f in files)
            {
                long t0 = Stopwatch.GetTimestamp();
                List<Page> pages = [.. conv.Convert(f).Select(p => p.Page)];
                best[f] = Math.Min(best[f], Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                if (r == runs - 1)
                    foreach (Page p in pages)
                        foreach (var (k, v) in p.Timings)
                            if (k.EndsWith("_ms", StringComparison.Ordinal)) stages[k] = stages.GetValueOrDefault(k) + v;
            }
        }

        foreach (string f in files) Console.WriteLine($"{Path.GetFileName(f)}\t{best[f]:F0}");
        Console.WriteLine($"TOTAL\t{best.Values.Sum():F0}");
        Console.WriteLine("stages(last run, ms): " + string.Join(", ", stages.Select(kv => $"{kv.Key}: {kv.Value:F0}")));
        return 0;
    }

    /// <summary><c>--tune NAME=VALUE</c>: one setting of <see cref="ReadingTuning"/> changed, or null.</summary>
    private static ReadingTuning? Tune(ReadingTuning t, string? arg)
    {
        if (arg is null || arg.Split('=', 2) is not [string name, string value]) return null;
        if (!double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double v)) return null;
        return name switch
        {
            "batch" => t with { RecognizerBatch = (int)v },
            "batch-width" => t with { RecognizerBatchWidth = (int)v },
            "hw-conf" => t with { HandwritingConfidence = v },
            "hw-lexskip" => t with { HandwritingLexiconSkip = v },
            "hw-page" => t with { HandwritingPageShare = v },
            "hw-page-conf" => t with { HandwritingPageConfidence = v },
            "math-cues" => t with { MathCues = (int)v },
            "lazy-r6" => t with { LazyExpertRouter = v != 0 },
            _ => null,
        };
    }

    // ----------------------------------------------------------------- download

    private const string Repo = "greasebird/myna-ocr";

    /// <summary><c>nano-ocr download [--models DIR]</c>: every file of the released model folder on Hugging Face.</summary>
    private static int Download(string[] args)
    {
        string dir = "myna_models";
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--models" && i + 1 < args.Length) dir = args[++i];
            else if (args[i] is "-h" or "--help")
            {
                Console.WriteLine("usage: nano-ocr download [--models DIR]\n\nFetch the released model folder (Hugging Face " + Repo + ").");
                return 0;
            }
            else return Error($"unrecognized arguments: {args[i]}");
        }

        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
            http.DefaultRequestHeaders.UserAgent.ParseAdd("nano-ocr-dotnet");
            using JsonDocument api = JsonDocument.Parse(http.GetStringAsync($"https://huggingface.co/api/models/{Repo}").GetAwaiter().GetResult());
            List<string> files = [.. api.RootElement.GetProperty("siblings").EnumerateArray().Select(s => s.GetProperty("rfilename").GetString()!)
                .Where(f => !f.StartsWith('.') && !f.Contains("/."))];
            Directory.CreateDirectory(dir);
            foreach (string f in files)
            {
                string dst = Path.GetFullPath(Path.Combine(dir, f));
                if (!dst.StartsWith(Path.GetFullPath(dir), StringComparison.Ordinal)) continue;   // a file name that leaves the folder
                Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
                string url = $"https://huggingface.co/{Repo}/resolve/main/{string.Join('/', f.Split('/').Select(Uri.EscapeDataString))}";
                using HttpResponseMessage r = http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead).GetAwaiter().GetResult();
                r.EnsureSuccessStatusCode();
                string tmp = dst + ".part";
                using (FileStream fs = File.Create(tmp)) r.Content.ReadAsStream().CopyTo(fs);
                File.Move(tmp, dst, overwrite: true);
                Console.Error.WriteLine($"{f}: {new FileInfo(dst).Length:N0} bytes");
            }

            Console.Error.WriteLine($"{files.Count} files -> {dir}");
            return 0;
        }
        catch (Exception e) when (e is HttpRequestException or IOException or JsonException or TaskCanceledException)
        {
            Console.Error.WriteLine($"download: {e.Message}");
            return 1;
        }
    }
}

/// <summary>A minimal PNG writer (8-bit RGB, filter 0, zlib) for the overlay images.</summary>
internal static class Png
{
    public static byte[] EncodeRgb(RgbImage img)
    {
        int w = img.Width, h = img.Height;
        var raw = new byte[h * (1 + 3 * w)];
        for (int y = 0; y < h; y++) img.Pixels.AsSpan(y * 3 * w, 3 * w).CopyTo(raw.AsSpan(y * (1 + 3 * w) + 1));
        using var ms = new MemoryStream();
        ms.Write([0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        var ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr, w);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4), h);
        ihdr[8] = 8;
        ihdr[9] = 2;
        Chunk(ms, "IHDR", ihdr);
        Chunk(ms, "IDAT", Zlib.Compress(raw, 6));
        Chunk(ms, "IEND", []);
        return ms.ToArray();
    }

    private static readonly uint[] Table = [.. Enumerable.Range(0, 256).Select(n =>
    {
        uint c = (uint)n;
        for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        return c;
    })];

    private static uint Crc(uint c, ReadOnlySpan<byte> data)
    {
        foreach (byte b in data) c = Table[(c ^ b) & 0xFF] ^ (c >> 8);
        return c;
    }

    private static void Chunk(Stream s, string type, ReadOnlySpan<byte> data)
    {
        Span<byte> b4 = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(b4, data.Length);
        s.Write(b4);
        byte[] t = Encoding.ASCII.GetBytes(type);
        s.Write(t);
        s.Write(data);
        uint crc = Crc(Crc(0xFFFFFFFFu, t), data) ^ 0xFFFFFFFFu;
        BinaryPrimitives.WriteUInt32BigEndian(b4, crc);
        s.Write(b4);
    }
}
