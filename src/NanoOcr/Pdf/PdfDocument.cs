using NanoOcr.Imaging;
using XRay.Pdf.Annotations;
using XRay.Pdf.Graphics;

namespace NanoOcr.Pdf;

/// <summary>The PDF cannot be opened: corrupt, not a PDF, or locked by a password.</summary>
public sealed class PdfException(string message, bool needsPassword = false, Exception? innerException = null) : IOException(message, innerException)
{
    /// <summary>Whether the failure was a missing or wrong password.</summary>
    public bool NeedsPassword { get; } = needsPassword;
}

/// <summary>An open PDF document (X-Ray.Pdf). Its pages may be read from several threads at once. Dispose to release it.</summary>
public sealed class PdfDocument : IDisposable
{
    private readonly XRay.Pdf.PdfDocument _doc;
    private bool _disposed;

    private PdfDocument(byte[] bytes, string? password)
    {
        _doc = PdfSource.Open(bytes, password, static (message, needsPassword, inner) => new PdfException(message, needsPassword, inner));
        PageCount = _doc.Pages.Count;
    }

    /// <summary>Number of pages.</summary>
    public int PageCount { get; }

    /// <summary>Opens a PDF from bytes.</summary>
    /// <param name="bytes">The file's bytes; not to be changed while the document is open.</param>
    /// <param name="password">The password, if any.</param>
    /// <param name="freshLibrary">Without effect: no state is shared between documents. Kept for callers written when PDFium read
    /// the files.</param>
    public static PdfDocument Open(byte[] bytes, string? password = null, bool freshLibrary = false) => new(bytes, password);

    /// <summary>Opens a PDF file (see <see cref="Open(byte[], string?, bool)"/>).</summary>
    public static PdfDocument Open(string path, string? password = null, bool freshLibrary = false) => new(File.ReadAllBytes(path), password);

    /// <summary>Whether the bytes say PDF (the header may follow a little junk, as Python's check allows).</summary>
    public static bool IsPdf(ReadOnlySpan<byte> head)
    {
        ReadOnlySpan<byte> marker = "%PDF-"u8;
        return head[..Math.Min(head.Length, 1024)].IndexOf(marker) >= 0;
    }

    /// <summary>Whether the file at <paramref name="path"/> is a PDF.</summary>
    public static bool IsPdf(string path)
    {
        using FileStream f = File.OpenRead(path);
        var buf = new byte[1024];
        int n = f.ReadAtLeast(buf, 1024, throwOnEndOfStream: false);
        return IsPdf(buf.AsSpan(0, n));
    }

    /// <summary>Loads page <paramref name="index"/>.</summary>
    public PdfPage GetPage(int index)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)index >= (uint)PageCount) throw new PdfException($"cannot load page {index + 1}");
        return new PdfPage(_doc.Pages[index]);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _doc.Dispose();
    }
}

/// <summary>A PDF page. Dispose to release what was read of it.</summary>
public sealed class PdfPage : IDisposable
{
    private readonly PdfPageSource _page;

    internal PdfPage(XRay.Pdf.PdfPage page) => _page = new PdfPageSource(page);

    /// <summary>Width in points (as rendered: rotation applied).</summary>
    public float Width => _page.Width;

    /// <summary>Height in points.</summary>
    public float Height => _page.Height;

    /// <summary>The page's /Rotate in degrees, clockwise.</summary>
    public int Rotation => _page.Rotation;

    /// <inheritdoc cref="PdfPageSource.Annotations"/>
    internal IReadOnlyList<PdfAnnotation> Annotations => _page.Annotations;

    /// <inheritdoc cref="PdfPageSource.Objects"/>
    internal List<PageObject> Objects => _page.Objects;

    /// <inheritdoc cref="PdfPageSource.Text"/>
    internal TextPage Text => _page.Text;

    /// <inheritdoc cref="PdfPageSource.ToDevice"/>
    internal Matrix ToDevice(int width, int height) => _page.ToDevice(width, height);

    /// <summary>
    /// The page in 8-bit gray, white where nothing is painted: <c>ceil(width · scale)</c> x <c>ceil(height · scale)</c> pixels (the size
    /// as displayed), the page's frame stretched to whole pixels. Annotations are drawn with their appearance; form fields are not,
    /// as pypdfium2 without <c>init_forms</c>.
    /// </summary>
    public GrayImage Render(double scale)
    {
        if (!_page.TrySize(scale, out int w, out int h)) throw new PdfException($"cannot render a {w}x{h} page");
        var image = new GrayImage(w, h);
        _page.Render(image.Pixels, w, h);
        return image;
    }

    /// <inheritdoc />
    public void Dispose() => _page.Release();
}
