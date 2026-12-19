using MynaOcr.Imaging;

namespace MynaOcr;

/// <summary>One converted page: its index in the file, the <see cref="MynaOcr.Page"/> (segments, blocks in reading order),
/// the reading-order HTML and the page JSON (<c>export.page_json</c>).</summary>
public sealed class OcrPage(int index, Page page)
{
    /// <summary>The page's index in its file (0-based).</summary>
    public int Index { get; } = index;

    /// <summary>Segments, blocks (in reading order, with labels and table HTML), size, rotation, resolution.</summary>
    public Page Page { get; } = page;

    /// <summary>The page as HTML in reading order.</summary>
    public string Html => Page.Html;

    /// <summary><c>export.page_json(page, index)</c> as a JSON string: blocks, lines and words with boxes in pixels, 0..1
    /// and points.</summary>
    public string Json => PyJson.Dumps(Export.PageJson(Page, Index), 1);
}

/// <summary>
/// The library entry point: reads PDFs (text layer, OCR where the page is a scan or has image areas) and images (PNG,
/// JPEG, TIFF incl. multi-page, ...) with the released Myna OCR model folder.
/// <code>
/// var ocr = new MynaOCR("myna_models", threads: 4);
/// foreach (OcrPage p in ocr.Convert("paper.pdf")) File.WriteAllText($"p{p.Index}.html", p.Html);
/// </code>
/// Use one instance per thread (pdfium calls are serialised by a process-wide lock). <paramref name="threads"/> is the number of threads the model kernels use per page (0: all cores).
/// </summary>
public sealed class MynaOCR(string modelDir, int threads = 1)
{
    private readonly Converter _conv = new(modelDir, threads);

    /// <summary>The underlying converter (the stages, each model, and <see cref="Converter.PageFromPdf"/> /
    /// <see cref="Converter.PageFromImage"/>).</summary>
    public Converter Converter => _conv;

    /// <summary>Each page of a PDF or multi-page TIFF (the first <paramref name="maxPages"/> when &gt; 0), or the one page
    /// of another image file. PDF or image is decided by the file's bytes.</summary>
    public IEnumerable<OcrPage> Convert(string path, int maxPages = 0) =>
        _conv.Convert(path, maxPages).Select(p => new OcrPage(p.Index, p.Page));

    /// <summary>A page image in memory (gray uint8) read by OCR. <paramref name="dpi"/>: its resolution (0: unknown, 200
    /// is assumed for point sizes).</summary>
    public OcrPage ConvertImage(GrayImage gray, double dpi = 0) => new(0, _conv.ConvertImage(gray, dpi));

    /// <summary>An encoded image (PNG, JPEG, BMP, WebP, ...; the first frame) read by OCR.</summary>
    public OcrPage ConvertImage(byte[] encoded, double dpi = 0) =>
        ConvertImage(ImageIO.Decode(encoded) is { Count: > 0 } f ? f[0] : throw new InputException("not a readable image"), dpi);

    /// <summary>The whole file as the CLI's <c>&lt;name&gt;.json</c>: <c>{"file": ..., "pages": [page_json ...]}</c>.</summary>
    public string ConvertToJson(string path, int maxPages = 0) =>
        Export.DocumentJson(path, [.. _conv.Convert(path, maxPages).Select(p => p.Page)]);

    /// <summary>The whole file as the CLI's <c>&lt;name&gt;.html</c>: the pages' HTML joined by newlines.</summary>
    public string ConvertToHtml(string path, int maxPages = 0) =>
        Export.DocumentHtml(_conv.Convert(path, maxPages).Select(p => p.Page));
}
