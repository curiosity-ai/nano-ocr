using System.Buffers;
using XRay.Pdf;
using XRay.Pdf.Annotations;
using XRay.Pdf.Content;
using XRay.Pdf.Fonts.Cmaps;
using XRay.Pdf.Fonts.Standard14;
using XRay.Pdf.Graphics;
using XRay.Pdf.Rendering;
using XRay.Pdf.Security;

namespace NanoOcr.Pdf;

/// <summary>
/// Opens PDFs with X-Ray.Pdf. This file and the text page beside it (<c>Geometry</c>, <c>PageContent</c>, <c>FontFacts</c>,
/// <c>TextPage</c>, <c>WebLinks</c>) are compiled into PicoOCR too (pico/src/PicoOcr/PicoOcr.csproj): they stay internal and use nothing of
/// this library but <c>PyUnicode</c> and <c>PyNormalize</c>.
/// </summary>
internal static class PdfSource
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

    /// <summary>Opens a document that has at least one page; <paramref name="error"/> makes the exception from the message, whether a
    /// password is missing or wrong, and the cause.</summary>
    public static XRay.Pdf.PdfDocument Open(byte[] bytes, string? password, Func<string, bool, Exception?, Exception> error)
    {
        XRay.Pdf.PdfDocument doc;
        try
        {
            doc = password is null ? Engine.Value.Open(bytes.AsMemory()) : Engine.Value.Open(bytes.AsMemory(), new PdfPassword(password));
        }
        catch (PdfPasswordException e)
        {
            throw error("password-protected PDF (pass a password)", true, e);
        }
        catch (Exception e) when (e is FormatException or InvalidDataException or NotSupportedException or InvalidOperationException
            or System.Security.Cryptography.CryptographicException)
        {
            throw error($"cannot open the PDF ({e.Message})", false, e);
        }

        if (doc.Pages.Count > 0) return doc;
        doc.Dispose();
        throw error("cannot open the PDF (it has no pages)", false, null);
    }
}

/// <summary>A page: its size, what it paints, its text layer and its image.</summary>
internal sealed class PdfPageSource
{
    private const int MaxStripPixels = 1 << 24;

    private readonly XRay.Pdf.PdfPage _page;
    private readonly bool _tiesLeft;
    // page space to points as displayed: rotated, origin at the bottom left of the crop box, y up
    private readonly Matrix _shown;
    private PageContent? _content;
    private TextPage? _text;

    /// <param name="page">The page.</param>
    /// <param name="tiesLeft">Whether a line of as many left-to-right runs as right-to-left ones is read from the left (<see cref="TextPage"/>).</param>
    public PdfPageSource(XRay.Pdf.PdfPage page, bool tiesLeft = false)
    {
        (_page, _tiesLeft) = (page, tiesLeft);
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

    /// <summary>Width and height in points as rendered: rotation applied.</summary>
    public float Width { get; }
    public float Height { get; }

    /// <summary>The page's /Rotate in degrees, clockwise.</summary>
    public int Rotation { get; }

    /// <summary>The annotations with a readable dictionary, in the page's order.</summary>
    public IReadOnlyList<PdfAnnotation> Annotations => _page.Annotations;

    /// <summary>What the page paints, read once.</summary>
    public List<PageObject> Objects => (_content ??= PageContent.Read(_page, new FontFactsCache())).Objects;

    /// <summary>The page's text layer, read once.</summary>
    public TextPage Text => _text ??= new TextPage(Objects, MatrixF.From(ToDevice((int)Width, (int)Height)), Width, Height, _tiesLeft);

    /// <summary>The transform from page space to the pixels of a <paramref name="width"/> x <paramref name="height"/> render (y down).</summary>
    public Matrix ToDevice(int width, int height) =>
        Width == 0 || Height == 0 ? Matrix.Identity : _shown * new Matrix((double)width / Width, 0, 0, -(double)height / Height, 0, height);

    /// <summary>The pixels of a render at <paramref name="scale"/> pixels per point; false for a size that cannot be drawn.</summary>
    public bool TrySize(double scale, out int w, out int h)
    {
        w = (int)Math.Ceiling(Width * scale);
        h = (int)Math.Ceiling(Height * scale);
        return w >= 1 && h >= 1 && (long)w * h <= Array.MaxLength && w <= MaxStripPixels;
    }

    /// <summary>Draws the page, stretched to <paramref name="w"/> x <paramref name="h"/>, in 8-bit gray on white: its content and its
    /// annotations' appearances, no form fields.</summary>
    public void Render(byte[] image, int w, int h)
    {
        // a page of the size of a poster is drawn in strips, so that its colours never take more than the pixels of a large scan
        int strip = Math.Min(h, Math.Max(1, MaxStripPixels / w));
        byte[] pixels = ArrayPool<byte>.Shared.Rent(strip * w * 4);
        try
        {
            DisplayList list = _page.CreateDisplayList(DisplayLayers.Content | DisplayLayers.Annotations, DisplayIntent.View, PdfSource.Limits);
            Matrix device = ToDevice(w, h);
            // a scan of few dots per inch is enlarged smoothly: letters with steps are read worse
            using var rasterizer = new SoftwareRasterizer { ScaledImageDecode = true, InterpolateImages = true };
            for (int y = 0; y < h; y += strip)
            {
                int rows = Math.Min(strip, h - y);
                pixels.AsSpan(0, rows * w * 4).Fill(byte.MaxValue);
                using (var bitmap = new Bitmap(pixels.AsMemory(0, rows * w * 4), w, rows, w * 4))
                    rasterizer.Render(list, bitmap, device * Matrix.CreateTranslation(0, -y));
                // PDFium's weights, so that a colour gives the gray the models' thresholds were set on
                Span<byte> gray = image.AsSpan(y * w, rows * w);
                for (int i = 0, p = 0; i < gray.Length; i++, p += 4)
                    gray[i] = (byte)((pixels[p] * 11 + pixels[p + 1] * 59 + pixels[p + 2] * 30) / 100);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(pixels);
        }
    }

    /// <summary>Forgets what was read of the page.</summary>
    public void Release()
    {
        _content = null;
        _text = null;
    }
}
