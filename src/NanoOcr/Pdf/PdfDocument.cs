using System.Buffers;
using NanoOcr.Imaging;
using XRay.Pdf;
using XRay.Pdf.Annotations;
using XRay.Pdf.Content;
using XRay.Pdf.Fonts.Cmaps;
using XRay.Pdf.Fonts.Standard14;
using XRay.Pdf.Graphics;
using XRay.Pdf.Rendering;
using XRay.Pdf.Security;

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
    // a page is read once or twice and then done with, so little is kept: a long scan stays flat
    private static readonly Lazy<PdfEngine> Engine = new(static () => new PdfEngine(new PdfOptions()
        .UseStandard14Fonts().UsePredefinedCMaps()
        .WithContentCacheBudget(8L << 20).WithImageCacheBudget(16L << 20).WithDisplayListCacheBudget(0)));

    /// <summary>
    /// What one page's forms, patterns and glyph procedures may run: a file of 60 KB can otherwise ask for gigabytes. Past it a further
    /// form is left out.
    /// </summary>
    internal static readonly ContentOptions Limits = new ContentOptions().WithMaxNestedContentLength(16L << 20);

    private readonly XRay.Pdf.PdfDocument _doc;
    private bool _disposed;

    private PdfDocument(byte[] bytes, string? password)
    {
        try
        {
            _doc = password is null ? Engine.Value.Open(bytes.AsMemory()) : Engine.Value.Open(bytes.AsMemory(), new PdfPassword(password));
        }
        catch (PdfPasswordException e)
        {
            throw new PdfException("password-protected PDF (pass a password)", needsPassword: true, e);
        }
        catch (Exception e) when (e is FormatException or InvalidDataException or NotSupportedException or InvalidOperationException
            or System.Security.Cryptography.CryptographicException)
        {
            throw new PdfException($"cannot open the PDF ({e.Message})", innerException: e);
        }

        PageCount = _doc.Pages.Count;
        if (PageCount > 0) return;
        _doc.Dispose();
        throw new PdfException("cannot open the PDF (it has no pages)");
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
    private readonly XRay.Pdf.PdfPage _page;
    // page space to points as displayed: rotated, origin at the bottom left of the crop box, y up
    private readonly Matrix _shown;
    private PageContent? _content;
    private TextPage? _text;

    internal PdfPage(XRay.Pdf.PdfPage page)
    {
        _page = page;
        // the size is the crop box in points; a UserUnit is left out, as Python's PDFium does
        PdfRectangle box = page.CropBox;
        float left = (float)box.Left, bottom = (float)box.Bottom, right = (float)box.Right, top = (float)box.Top;
        Rotation = page.Rotation;
        (Width, Height) = Rotation % 180 == 0 ? (right - left, top - bottom) : (top - bottom, right - left);
        _shown = Rotation switch
        {
            90 => new Matrix(0, -1, 1, 0, -bottom, right),
            180 => new Matrix(-1, 0, 0, -1, right, top),
            270 => new Matrix(0, 1, -1, 0, top, -left),
            _ => new Matrix(1, 0, 0, 1, -left, -bottom),
        };
    }

    /// <summary>Width in points (as rendered: rotation applied).</summary>
    public float Width { get; }

    /// <summary>Height in points.</summary>
    public float Height { get; }

    /// <summary>The page's /Rotate in degrees, clockwise.</summary>
    public int Rotation { get; }

    /// <summary>The annotations with a readable dictionary, in the page's order.</summary>
    internal IReadOnlyList<PdfAnnotation> Annotations => _page.Annotations;

    /// <summary>What the page paints, read once.</summary>
    internal List<PageObject> Objects => (_content ??= PageContent.Read(_page, new FontFactsCache())).Objects;

    /// <summary>The page's text layer, read once.</summary>
    internal TextPage Text => _text ??= new TextPage(Objects, MatrixF.From(ToDevice((int)Width, (int)Height)), Width, Height);

    /// <summary>The transform from page space to the pixels of a <paramref name="width"/> x <paramref name="height"/> render (y down).</summary>
    internal Matrix ToDevice(int width, int height) =>
        Width == 0 || Height == 0 ? Matrix.Identity : _shown * new Matrix((double)width / Width, 0, 0, -(double)height / Height, 0, height);

    private const int MaxStripPixels = 1 << 24;

    /// <summary>
    /// The page in 8-bit gray, white where nothing is painted: <c>ceil(width · scale)</c> x <c>ceil(height · scale)</c> pixels (the size
    /// as displayed), the page's frame stretched to whole pixels. Annotations are drawn with their appearance; form fields are not,
    /// as pypdfium2 without <c>init_forms</c>.
    /// </summary>
    public GrayImage Render(double scale)
    {
        int w = (int)Math.Ceiling(Width * scale), h = (int)Math.Ceiling(Height * scale);
        if (w < 1 || h < 1 || (long)w * h > Array.MaxLength || w > MaxStripPixels) throw new PdfException($"cannot render a {w}x{h} page");
        var image = new GrayImage(w, h);
        // a page of the size of a poster is drawn in strips, so that its colours never take more than the pixels of a large scan
        int strip = Math.Min(h, Math.Max(1, MaxStripPixels / w)), length = strip * w * 4;
        byte[] pixels = ArrayPool<byte>.Shared.Rent(length);
        try
        {
            DisplayList list = _page.CreateDisplayList(DisplayLayers.Content | DisplayLayers.Annotations, DisplayIntent.View, PdfDocument.Limits);
            Matrix device = ToDevice(w, h);
            using var rasterizer = new SoftwareRasterizer { ScaledImageDecode = true };
            for (int y = 0; y < h; y += strip)
            {
                int rows = Math.Min(strip, h - y);
                pixels.AsSpan(0, rows * w * 4).Fill(byte.MaxValue);
                using (var bitmap = new Bitmap(pixels.AsMemory(0, rows * w * 4), w, rows, w * 4))
                    rasterizer.Render(list, bitmap, device * Matrix.CreateTranslation(0, -y));
                // PDFium's weights, so that a colour gives the gray the models' thresholds were set on
                Span<byte> gray = image.Pixels.AsSpan(y * w, rows * w);
                for (int i = 0, p = 0; i < gray.Length; i++, p += 4)
                    gray[i] = (byte)((pixels[p] * 11 + pixels[p + 1] * 59 + pixels[p + 2] * 30) / 100);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(pixels);
        }

        return image;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _content = null;
        _text = null;
    }
}
