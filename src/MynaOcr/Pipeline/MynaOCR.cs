using MynaOcr.Imaging;
using MynaOcr.Markdown;

namespace MynaOcr;

/// <summary>One converted page: its index in the file, the <see cref="MynaOcr.Page"/> (segments, blocks in reading order),
/// the reading-order HTML, the page JSON (<c>export.page_json</c>) and the PaddleOCR-style markdown.</summary>
public sealed class OcrPage
{
    /// <summary>A page of <paramref name="inputPath"/> (empty for in-memory input) with its markdown elements.</summary>
    public OcrPage(int index, Page page, string inputPath = "")
    {
        Index = index;
        Page = page;
        InputPath = inputPath;
        Elements = PageMarkdown.Elements(page);
    }

    /// <summary>The page's index in its file (0-based).</summary>
    public int Index { get; }

    /// <summary>The file the page came from (empty for in-memory input).</summary>
    public string InputPath { get; }

    /// <summary>Segments, blocks (in reading order, with labels and table HTML), size, rotation, resolution, and the
    /// page-type verdict when pages are classified.</summary>
    public Page Page { get; }

    /// <summary>The page as HTML in reading order (Python's output, byte for byte).</summary>
    public string Html => Page.Html;

    /// <summary><c>export.page_json(page, index)</c> as a JSON string: blocks, lines and words with boxes in pixels, 0..1
    /// and points.</summary>
    public string Json => PyJson.Dumps(Export.PageJson(Page, Index), 1);

    /// <summary>The page's blocks as markdown elements (the same text as <see cref="Html"/>).</summary>
    public IReadOnlyList<PageElement> Elements { get; }

    /// <summary>
    /// The page as PaddleOCR-style markdown (<see cref="MarkdownWriter"/>), with the document-level passes of
    /// <see cref="MynaOcrOptions.Markdown"/> applied when the page came from <see cref="MynaOCR"/>.
    /// </summary>
    public string Markdown
    {
        get => _markdown ??= PageMarkdown.Write(Page);
        internal set => _markdown = value;
    }

    private string? _markdown;
}

/// <summary>
/// The library entry point: reads PDFs (text layer, OCR where the page is a scan or has image areas) and images (PNG,
/// JPEG, TIFF incl. multi-page, ...) with the released Myna OCR model folder.
/// <code>
/// var ocr = new MynaOCR(new MynaOcrOptions { ModelDir = "myna_models" });   // or no ModelDir with MynaOCR.Models referenced
/// foreach (OcrPage p in ocr.Convert("paper.pdf")) File.WriteAllText($"p{p.Index}.md", p.Markdown);
/// </code>
/// Use one instance per thread (pdfium calls are serialised by a process-wide lock).
/// </summary>
public sealed class MynaOCR
{
    private readonly Converter _conv;
    private Converter.Pool? _pool;

    /// <summary>A reader with <paramref name="options"/> (defaults: the models of the <c>MynaOCR.Models</c> package, every
    /// core, Python's behaviour).</summary>
    public MynaOCR(MynaOcrOptions? options = null)
    {
        Options = options ?? new MynaOcrOptions();
        _conv = new Converter(Options);
    }

    /// <summary>A reader over the model folder <paramref name="modelDir"/>; <paramref name="threads"/> is the number of
    /// threads the model kernels use per page (0: all cores).</summary>
    public MynaOCR(string modelDir, int threads = 1)
        : this(new MynaOcrOptions { ModelDir = modelDir, Threads = threads })
    {
    }

    /// <summary>The options this reader was built with.</summary>
    public MynaOcrOptions Options { get; }

    /// <summary>The underlying converter (the stages, each model, and <see cref="Converter.PageFromPdf"/> /
    /// <see cref="Converter.PageFromImage"/>).</summary>
    public Converter Converter => _conv;

    /// <summary>Each page of a PDF or multi-page TIFF (the first <paramref name="maxPages"/> when &gt; 0), or the one page
    /// of another image file. PDF or image is decided by the file's bytes. When <see cref="MynaOcrOptions.Markdown"/> needs
    /// the whole document (title levels, table merging), the pages are held until the last one is read.</summary>
    public IEnumerable<OcrPage> Convert(string path, int maxPages = 0) =>
        Finished(_conv.Convert(path, maxPages).Select(p =>
        {
            if (p.Page.Dpi == 0 && Options.Dpi != 0) p.Page.Dpi = Options.Dpi;
            return new OcrPage(p.Index, p.Page, path);
        }));

    /// <summary>
    /// Many files, pages read concurrently: <see cref="MynaOcrOptions.Threads"/> pages at a time, each with its share of
    /// the kernel threads (one when there are at least as many pages as threads), on converters that share the models.
    /// The throughput form of <see cref="Convert"/>: every page reads exactly as <see cref="Convert"/> reads it; PDF pages
    /// are loaded one after another (pdfium is not thread-safe) and read concurrently. Results come in input order: the
    /// file's pages (document passes applied), or the error that stopped it.
    /// </summary>
    public IEnumerable<(string Path, IReadOnlyList<OcrPage>? Pages, Exception? Error)> ConvertMany(IEnumerable<string> paths,
        int maxPages = 0, CancellationToken cancellationToken = default)
    {
        string[] all = [.. paths];
        int workers = Options.Threads > 0 ? Options.Threads : Environment.ProcessorCount;
        foreach (var (path, pages, err) in Converter.ConvertMany(_pool ??= new Converter.Pool(Options), all, maxPages, workers, cancellationToken))
        {
            if (pages is null)
            {
                yield return (path, null, err);
                continue;
            }

            List<OcrPage> done = [.. Finished(pages.Select(p =>
            {
                if (p.Page.Dpi == 0 && Options.Dpi != 0) p.Page.Dpi = Options.Dpi;
                return new OcrPage(p.Index, p.Page, path);
            }))];
            yield return (path, done, null);
        }
    }

    /// <summary>A page image in memory (gray uint8) read by OCR. <paramref name="dpi"/>: its resolution (0:
    /// <see cref="MynaOcrOptions.Dpi"/>).</summary>
    public OcrPage ConvertImage(GrayImage gray, double dpi = 0) =>
        Finished([new OcrPage(0, _conv.ConvertImage(gray, dpi != 0 ? dpi : Options.Dpi))]).Single();

    /// <summary>An encoded image (PNG, JPEG, BMP, WebP, ...; the first frame) read by OCR.</summary>
    public OcrPage ConvertImage(byte[] encoded, double dpi = 0) =>
        ConvertImage(ImageIO.Decode(encoded) is { Count: > 0 } f ? f[0] : throw new InputException("not a readable image"), dpi);

    /// <summary>The whole file as the CLI's <c>&lt;name&gt;.json</c>: <c>{"file": ..., "pages": [page_json ...]}</c>.</summary>
    public string ConvertToJson(string path, int maxPages = 0) =>
        Export.DocumentJson(path, [.. _conv.Convert(path, maxPages).Select(p => p.Page)]);

    /// <summary>The whole file as the CLI's <c>&lt;name&gt;.html</c>: the pages' HTML joined by newlines.</summary>
    public string ConvertToHtml(string path, int maxPages = 0) =>
        Export.DocumentHtml(_conv.Convert(path, maxPages).Select(p => p.Page));

    /// <summary>The whole file as markdown: the pages' markdown (document passes applied) joined by a blank line.</summary>
    public string ConvertToMarkdown(string path, int maxPages = 0) =>
        MarkdownText(Convert(path, maxPages));

    /// <summary>Pages' markdown joined as one document (pages that render as nothing are skipped).</summary>
    public static string MarkdownText(IEnumerable<OcrPage> pages) =>
        string.Join("\n\n", pages.Select(p => p.Markdown).Where(m => m.Length > 0));

    /// <summary>
    /// A document's pages with the document-level markdown passes applied (<see cref="MarkdownDocument.Finish"/>): page by
    /// page when they need only the page itself (and the first page, for the title), held until the last page when they
    /// need them all.
    /// </summary>
    private IEnumerable<OcrPage> Finished(IEnumerable<OcrPage> pages)
    {
        if (Options.Markdown.NeedsDocument)
        {
            List<OcrPage> all = [.. pages];
            string[] md = MarkdownDocument.Finish([.. all.Select(p => p.Elements)], Options.Markdown, Options.KeepFurniture);
            for (int i = 0; i < all.Count; i++) all[i].Markdown = md[i];
            foreach (OcrPage p in all) yield return p;
            yield break;
        }

        foreach (OcrPage p in pages)
        {
            p.Markdown = MarkdownDocument.Finish([p.Elements], Options.Markdown, Options.KeepFurniture, first: p.Index == 0)[0];
            yield return p;
        }
    }
}
