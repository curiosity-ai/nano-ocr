using NanoOcr.Pdf;
using PicoOcr.Imaging;

namespace PicoOcr.Pdf;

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

    /// <summary>Opens a PDF from bytes, which are not to be changed while the document is open.</summary>
    public static PdfDocument Open(byte[] bytes, string? password = null) => new(bytes, password);

    /// <summary>Opens a PDF file.</summary>
    public static PdfDocument Open(string path, string? password = null) => new(File.ReadAllBytes(path), password);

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
        if ((uint)index >= (uint)PageCount)
        {
            throw new PdfException($"cannot load page {index + 1}");
        }

        return new PdfPage(_doc.Pages[index]);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            _doc.Dispose();
        }
    }
}

/// <summary>A loaded PDF page. Dispose to release what was read of it.</summary>
public sealed class PdfPage : IDisposable
{
    // as the build of PDFium this library read PDFs with before (8100)
    internal PdfPage(XRay.Pdf.PdfPage page) => Source = new PdfPageSource(page, tiesLeft: true);

    /// <summary>The page's objects and text.</summary>
    internal PdfPageSource Source { get; }

    /// <summary>Width in points (as rendered: rotation applied).</summary>
    public float Width => Source.Width;

    /// <summary>Height in points.</summary>
    public float Height => Source.Height;

    /// <summary>
    /// Renders the page in grayscale at <paramref name="scale"/> pixels per point, as pypdfium2's
    /// <c>page.render(scale=scale, grayscale=True)</c> does: an 8-bit image of <c>ceil(size · scale)</c>
    /// pixels, white where nothing is painted, with annotations and without form fields.
    /// </summary>
    public GrayImage Render(double scale)
    {
        if (!Source.TrySize(scale, out int w, out int h))
        {
            throw new PdfException($"cannot render a {w}x{h} page");
        }

        var image = new GrayImage(w, h);
        Source.Render(image.Pixels, w, h);
        return image;
    }

    /// <inheritdoc />
    public void Dispose() => Source.Release();
}
