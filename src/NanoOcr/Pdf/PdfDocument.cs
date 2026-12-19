using System.Runtime.InteropServices;
using NanoOcr.Imaging;

namespace NanoOcr.Pdf;

/// <summary>The PDF cannot be opened: corrupt, not a PDF, or locked by a password.</summary>
public sealed class PdfException(string message, bool needsPassword = false) : IOException(message)
{
    /// <summary>Whether the failure was a missing or wrong password.</summary>
    public bool NeedsPassword { get; } = needsPassword;
}

/// <summary>An open PDF document (PDFium). Dispose to release it.</summary>
public sealed class PdfDocument : IDisposable
{
    private readonly GCHandle _pin;
    private IntPtr _doc;

    private static int _open;

    private PdfDocument(byte[] bytes, string? password, bool freshLibrary)
    {
        Pdfium.EnsureInitialized();
        if (freshLibrary)
        {
            lock (Pdfium.Lock)
            {
                // pipeline.Converter.convert: "pdfium keeps font state across documents (the first document using a font
                // gets other glyph boxes than later ones)": a fresh library per document while no other is open
                if (_open == 0) Pdfium.Reinitialize();
            }
        }

        _pin = GCHandle.Alloc(bytes, GCHandleType.Pinned);
        lock (Pdfium.Lock)
        {
            _doc = Pdfium.FPDF_LoadMemDocument64(_pin.AddrOfPinnedObject(), (nuint)bytes.Length, password);
            if (_doc == IntPtr.Zero)
            {
                uint err = Pdfium.FPDF_GetLastError();
                _pin.Free();
                throw err == Pdfium.FPDF_ERR_PASSWORD
                    ? new PdfException("password-protected PDF (pass a password)", needsPassword: true)
                    : new PdfException($"cannot open the PDF (pdfium error {err})");
            }

            PageCount = Pdfium.FPDF_GetPageCount(_doc);
            _open++;
        }
    }

    /// <summary>Number of pages.</summary>
    public int PageCount { get; }

    /// <summary>Opens a PDF from bytes.</summary>
    /// <param name="bytes">The file's bytes.</param>
    /// <param name="password">The password, if any.</param>
    /// <param name="freshLibrary">
    /// Re-initialize pdfium first when no other document is open, as <c>Converter.convert</c> does
    /// (<c>_library_scope.destroy_lib(); init_lib()</c>), so the reading does not depend on earlier documents.
    /// </param>
    public static PdfDocument Open(byte[] bytes, string? password = null, bool freshLibrary = false) => new(bytes, password, freshLibrary);

    /// <summary>Opens a PDF file (see <see cref="Open(byte[], string?, bool)"/>).</summary>
    public static PdfDocument Open(string path, string? password = null, bool freshLibrary = false) =>
        new(File.ReadAllBytes(path), password, freshLibrary);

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
        ObjectDisposedException.ThrowIf(_doc == IntPtr.Zero, this);
        lock (Pdfium.Lock)
        {
            IntPtr page = Pdfium.FPDF_LoadPage(_doc, index);
            if (page == IntPtr.Zero)
            {
                throw new PdfException($"cannot load page {index + 1}");
            }

            return new PdfPage(page);
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_doc != IntPtr.Zero)
        {
            lock (Pdfium.Lock)
            {
                Pdfium.FPDF_CloseDocument(_doc);
                _open--;
            }

            _doc = IntPtr.Zero;
            _pin.Free();
        }
    }
}

/// <summary>A loaded PDF page. Dispose to release it.</summary>
public sealed class PdfPage : IDisposable
{
    internal PdfPage(IntPtr handle)
    {
        Handle = handle;
        lock (Pdfium.Lock)
        {
            Width = Pdfium.FPDF_GetPageWidthF(handle);
            Height = Pdfium.FPDF_GetPageHeightF(handle);
        }
    }

    internal IntPtr Handle { get; private set; }

    /// <summary>Width in points (as rendered: rotation applied).</summary>
    public float Width { get; }

    /// <summary>Height in points.</summary>
    public float Height { get; }

    /// <summary>pypdfium2 <c>page.get_rotation()</c>: the page's /Rotate in degrees, clockwise.</summary>
    public int Rotation
    {
        get
        {
            lock (Pdfium.Lock) return Pdfium.FPDFPage_GetRotation(Handle) * 90;
        }
    }

    /// <summary>
    /// pypdfium2's <c>page.render(scale=scale, grayscale=True, draw_annots=True)</c> as <c>pdfpage.load_page</c> calls it:
    /// a packed 8-bit gray bitmap of <c>ceil(width · scale)</c> x <c>ceil(height · scale)</c> pixels (the size as
    /// displayed, float32 times a double), filled white (0xFFFFFFFF), rendered with <c>FPDF_GRAYSCALE | FPDF_ANNOT</c>
    /// at rotation 0 into pdfium's own frame. No form environment is initialised, so no form fields are drawn (as
    /// pypdfium2 without <c>init_forms</c>).
    /// </summary>
    public GrayImage Render(double scale)
    {
        int w = (int)Math.Ceiling(Width * scale), h = (int)Math.Ceiling(Height * scale);
        if (w < 1 || h < 1) throw new PdfException($"cannot render a {w}x{h} page");
        var image = new GrayImage(w, h);
        GCHandle pin = GCHandle.Alloc(image.Pixels, GCHandleType.Pinned);
        try
        {
            lock (Pdfium.Lock)
            {
                IntPtr bitmap = Pdfium.FPDFBitmap_CreateEx(w, h, Pdfium.FPDFBitmap_Gray, pin.AddrOfPinnedObject(), w);
                if (bitmap == IntPtr.Zero)
                {
                    throw new PdfException($"cannot allocate a {w}x{h} bitmap");
                }

                try
                {
                    Pdfium.FPDFBitmap_FillRect(bitmap, 0, 0, w, h, 0xFFFFFFFF);
                    Pdfium.FPDF_RenderPageBitmap(bitmap, Handle, 0, 0, w, h, 0, Pdfium.FPDF_GRAYSCALE | Pdfium.FPDF_ANNOT);
                }
                finally
                {
                    Pdfium.FPDFBitmap_Destroy(bitmap);
                }
            }
        }
        finally
        {
            pin.Free();
        }

        return image;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (Handle != IntPtr.Zero)
        {
            lock (Pdfium.Lock)
            {
                Pdfium.FPDF_ClosePage(Handle);
            }

            Handle = IntPtr.Zero;
        }
    }
}
