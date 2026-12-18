using System.Buffers.Binary;
using SkiaSharp;

namespace MynaOcr.Imaging;

/// <summary>
/// Port of <c>pipeline.py</c>'s image reading: <c>read_image</c>, <c>_over_white</c>, <c>_tiff_frames</c>,
/// <c>_png_has_alpha</c>, <c>image_dpi</c>.
/// </summary>
/// <remarks>
/// Gray decoding is <see cref="ImageIO"/> (what <c>cv2.imread(IMREAD_GRAYSCALE)</c> gives for PNG — libpng's
/// rgb_to_gray — and TIFF; JPEG colour images go through SkiaSharp and OpenCV's 14-bit weights, which is not
/// libjpeg's direct grayscale output, so a colour JPEG can differ by a level). Formats OpenCV does not read (GIF, ICO)
/// take Pillow's <c>convert("L")</c> weights. Transparent PNGs are decoded by <see cref="PngDecoder"/> and composited
/// with <c>_over_white</c>'s float32 arithmetic, including the wheel's IPP <c>cvtColor(BGR2GRAY)</c> on float32.
/// </remarks>
public static class ImageReader
{
    /// <summary><c>pipeline.read_image</c>: an image file as gray uint8. Throws <see cref="InputException"/> when unreadable.</summary>
    public static GrayImage ReadImage(string path)
    {
        GrayImage? gray = PngHasAlpha(path) ? OverWhite(path) : null;
        if (gray is not null)
        {
            return gray;
        }

        byte[] bytes;
        try
        {
            bytes = File.ReadAllBytes(path);
        }
        catch (IOException e)
        {
            throw new InputException($"{path}: {e.Message}", e);
        }

        if (TiffDecoder.IsTiff(bytes))
        {
            List<GrayImage> pages = TiffDecoder.Decode(bytes);
            if (pages.Count > 0)
            {
                return pages[0];
            }
        }
        else if (OpenCvReads(bytes))
        {
            List<GrayImage> pages = ImageIO.Decode(bytes);
            if (pages.Count > 0)
            {
                return pages[0];
            }
        }
        else if (PillowGray(bytes) is { } p)
        {
            return p;
        }

        throw new InputException($"{path}: not a PDF or a readable image");
    }

    /// <summary><c>pipeline._png_has_alpha</c>: the IHDR colour type is gray + alpha (4) or RGBA (6).</summary>
    public static bool PngHasAlpha(string path)
    {
        Span<byte> head = stackalloc byte[26];
        int n;
        using (FileStream f = File.OpenRead(path))
        {
            n = f.ReadAtLeast(head, 26, throwOnEndOfStream: false);
        }

        return n == 26 && PngDecoder.IsPng(head) && head[25] is 4 or 6;
    }

    /// <summary>
    /// <c>pipeline._over_white</c>: a PNG with transparency composited over white, as gray uint8; null when it is fully
    /// opaque (or not a 4-channel PNG). float32 throughout, as numpy computes it: <c>a = alpha / top</c>,
    /// <c>bgr = c·a + top·(1 − a)</c>, <c>gray = cvtColor(bgr, BGR2GRAY) · (255 / top)</c>, rounded half to even.
    /// </summary>
    public static GrayImage? OverWhite(string path)
    {
        PngDecoder.Image? im = PngDecoder.Decode(File.ReadAllBytes(path));
        if (im is null || im.ColorType is not (4 or 6))
        {
            return null;
        }

        int w = im.Width, h = im.Height, ch = im.Channels;
        float top = im.BitDepth == 16 ? 65535f : 255f;
        int n = w * h;
        var a = new float[n];
        float amin = float.PositiveInfinity;
        for (int i = 0; i < n; i++)
        {
            a[i] = im.Samples[(i * ch) + ch - 1] / top;
            amin = MathF.Min(amin, a[i]);
        }

        if (amin >= 1f)
        {
            return null;
        }

        // OpenCV gives BGRA (gray + alpha is expanded to B = G = R).
        var bgr = new float[n * 3];
        for (int i = 0; i < n; i++)
        {
            float r, g, b;
            if (ch == 2)
            {
                r = g = b = im.Samples[i * 2];
            }
            else
            {
                r = im.Samples[i * 4];
                g = im.Samples[(i * 4) + 1];
                b = im.Samples[(i * 4) + 2];
            }

            float ai = a[i], rest = top * (1f - ai);
            bgr[(i * 3) + 0] = (b * ai) + rest;
            bgr[(i * 3) + 1] = (g * ai) + rest;
            bgr[(i * 3) + 2] = (r * ai) + rest;
        }

        float[] gray = BgrToGrayFloat(bgr, w, h);
        float k = (float)(255.0 / top);   // the Python float 255.0 / top, narrowed (NEP 50)
        var dst = new GrayImage(w, h);
        for (int i = 0; i < n; i++)
        {
            float v = MathF.Round(gray[i] * k, MidpointRounding.ToEven);
            dst.Pixels[i] = (byte)Math.Clamp(v, 0f, 255f);
        }

        return dst;
    }

    /// <summary>
    /// <c>cv2.cvtColor(bgr_float32, COLOR_BGR2GRAY)</c> as the OpenCV 4.14 wheel computes it — Intel IPP's
    /// <c>ippiColorToGray_32f_C3C1R</c> with OpenCV's coefficients (0.114, 0.587, 0.299): per row, columns below
    /// <c>8·⌊w/8⌋</c> are <c>fma(R, 0.299, fma(B, 0.114, G·0.587))</c>; of the next four (when four remain), the even
    /// ones are <c>fma(R, 0.299, fma(G, 0.587, B·0.114))</c>; every other column takes the first form. Found by testing
    /// against the wheel on random data at every width up to 200 (no mismatch) and pinned by the fixtures.
    /// </summary>
    public static float[] BgrToGrayFloat(ReadOnlySpan<float> bgr, int w, int h)
    {
        const float Cb = 0.114f, Cg = 0.587f, Cr = 0.299f;
        var dst = new float[w * h];
        int t = w / 8 * 8;
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int o = ((y * w) + x) * 3;
                float b = bgr[o], g = bgr[o + 1], r = bgr[o + 2];
                bool alt = x >= t && w - t >= 4 && x < t + 4 && ((x - t) & 1) == 0;
                dst[(y * w) + x] = alt
                    ? MathF.FusedMultiplyAdd(r, Cr, MathF.FusedMultiplyAdd(g, Cg, b * Cb))
                    : MathF.FusedMultiplyAdd(r, Cr, MathF.FusedMultiplyAdd(b, Cb, g * Cg));
            }
        }

        return dst;
    }

    /// <summary><c>pipeline._tiff_frames</c>: the pages of a multi-page TIFF as gray images; null for anything else.</summary>
    public static List<GrayImage>? TiffFrames(string path)
    {
        Span<byte> head = stackalloc byte[4];
        using (FileStream f = File.OpenRead(path))
        {
            if (f.ReadAtLeast(head, 4, throwOnEndOfStream: false) < 4)
            {
                return null;
            }
        }

        if (!(head.SequenceEqual("II*\0"u8) || head.SequenceEqual("MM\0*"u8)))
        {
            return null;
        }

        List<GrayImage> pages = TiffDecoder.Decode(File.ReadAllBytes(path));
        return pages.Count < 2 ? null : pages;
    }

    /// <summary>
    /// <c>pipeline.image_dpi</c>: the resolution the file declares (Pillow's <c>info["dpi"][0]</c>), or 0 when it
    /// declares none or not more than 1. PNG <c>pHYs</c> in metres, JPEG JFIF density, TIFF X resolution (inch or cm),
    /// BMP pixels per metre.
    /// </summary>
    public static double ImageDpi(string path)
    {
        byte[] b;
        try
        {
            b = File.ReadAllBytes(path);
        }
        catch (IOException)
        {
            return 0.0;
        }

        double? d = null;
        try
        {
            d = PngDecoder.IsPng(b) ? PngDpi(b)
                : b.Length > 4 && b[0] == 0xFF && b[1] == 0xD8 ? JpegDpi(b)
                : TiffDecoder.IsTiff(b) ? TiffDpi(b)
                : b.Length > 54 && b[0] == 'B' && b[1] == 'M' ? BmpDpi(b)
                : null;
        }
        catch (Exception e) when (e is ArgumentException or IndexOutOfRangeException)
        {
            d = null;
        }

        return d is { } v && v > 1 ? v : 0.0;
    }

    private static double? PngDpi(byte[] b)
    {
        for (int pos = 8; pos + 12 <= b.Length;)
        {
            int len = BinaryPrimitives.ReadInt32BigEndian(b.AsSpan(pos));
            if (len < 0)
            {
                return null;
            }

            if (b[pos + 4] == 'p' && b[pos + 5] == 'H' && b[pos + 6] == 'Y' && b[pos + 7] == 's' && len >= 9)
            {
                uint px = BinaryPrimitives.ReadUInt32BigEndian(b.AsSpan(pos + 8));
                return b[pos + 16] == 1 ? px * 0.0254 : null;
            }

            if (b[pos + 4] == 'I' && b[pos + 5] == 'D' && b[pos + 6] == 'A' && b[pos + 7] == 'T')
            {
                return null; // Pillow reads pHYs only before the image data
            }

            pos += 12 + len;
        }

        return null;
    }

    private static double? JpegDpi(byte[] b)
    {
        for (int pos = 2; pos + 4 <= b.Length && b[pos] == 0xFF;)
        {
            int marker = b[pos + 1];
            int len = (b[pos + 2] << 8) | b[pos + 3];
            if (marker == 0xE0 && len >= 14 && b.AsSpan(pos + 4, 5).SequenceEqual("JFIF\0"u8))
            {
                int unit = b[pos + 11];
                int xd = (b[pos + 12] << 8) | b[pos + 13];
                return unit switch { 1 => xd, 2 => xd * 2.54, _ => null };
            }

            if (marker == 0xDA)
            {
                break;
            }

            pos += 2 + len;
        }

        return null;
    }

    private static double? TiffDpi(byte[] b)
    {
        bool le = b[0] == 'I';
        uint U32(int o) => le ? BinaryPrimitives.ReadUInt32LittleEndian(b.AsSpan(o)) : BinaryPrimitives.ReadUInt32BigEndian(b.AsSpan(o));
        int U16(int o) => le ? BinaryPrimitives.ReadUInt16LittleEndian(b.AsSpan(o)) : BinaryPrimitives.ReadUInt16BigEndian(b.AsSpan(o));
        int ifd = (int)U32(4);
        int count = U16(ifd);
        double? xres = null;
        int unit = 2;
        bool hasUnit = false;
        for (int i = 0; i < count; i++)
        {
            int e = ifd + 2 + (i * 12);
            int tag = U16(e);
            if (tag == 282)
            {
                int at = (int)U32(e + 8);
                uint num = U32(at), den = U32(at + 4);
                xres = den == 0 ? null : (double)num / den;
            }
            else if (tag == 296)
            {
                unit = U16(e + 8);
                hasUnit = true;
            }
        }

        if (xres is null)
        {
            return null;
        }

        return !hasUnit || unit == 2 ? xres : unit == 3 ? xres * 2.54 : null;
    }

    private static double? BmpDpi(byte[] b)
    {
        int ppm = BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(38));
        return ppm / 39.3701;
    }

    /// <summary>Formats the OpenCV wheel decodes (by signature); the rest go to the Pillow-style fallback.</summary>
    private static bool OpenCvReads(byte[] b) =>
        PngDecoder.IsPng(b)
        || (b.Length > 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF)
        || (b.Length > 12 && b[0] == 'R' && b[1] == 'I' && b[2] == 'F' && b[3] == 'F' && b[8] == 'W' && b[9] == 'E' && b[10] == 'B' && b[11] == 'P')
        || (b.Length > 2 && b[0] == 'B' && b[1] == 'M');

    /// <summary>Pillow's <c>Image.open(path).convert("L")</c> for the first frame: <c>(19595 R + 38470 G + 7471 B + 0x8000) ≫ 16</c>.</summary>
    private static GrayImage? PillowGray(byte[] bytes)
    {
        using var data = SKData.CreateCopy(bytes);
        using SKCodec? codec = SKCodec.Create(data);
        if (codec is null)
        {
            return null;
        }

        int w = codec.Info.Width, h = codec.Info.Height;
        var info = new SKImageInfo(w, h, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        var rgba = new byte[w * h * 4];
        unsafe
        {
            fixed (byte* p = rgba)
            {
                SKCodecResult r = codec.GetPixels(info, (IntPtr)p, w * 4, new SKCodecOptions(0));
                if (r is not (SKCodecResult.Success or SKCodecResult.IncompleteInput))
                {
                    return null;
                }
            }
        }

        var g = new GrayImage(w, h);
        for (int i = 0; i < w * h; i++)
        {
            g.Pixels[i] = (byte)(((rgba[i * 4] * 19595) + (rgba[(i * 4) + 1] * 38470) + (rgba[(i * 4) + 2] * 7471) + 0x8000) >> 16);
        }

        return g;
    }
}
