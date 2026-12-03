using SkiaSharp;

namespace NanoOcr.Imaging;

/// <summary>
/// An 8-bit three-channel image, interleaved B, G, R as <c>cv2.imread(path, IMREAD_COLOR)</c>
/// returns it (rows contiguous, no padding).
/// </summary>
public sealed class BgrImage
{
    /// <summary>A zero-filled image.</summary>
    public BgrImage(int width, int height)
        : this(width, height, new byte[checked(width * height * 3)])
    {
    }

    /// <summary>Wraps interleaved BGR bytes (at least <c>width·height·3</c>).</summary>
    public BgrImage(int width, int height, byte[] pixels)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfLessThan(pixels.Length, width * height * 3);
        Width = width;
        Height = height;
        Pixels = pixels;
    }

    /// <summary>Width in pixels.</summary>
    public int Width { get; }

    /// <summary>Height in pixels.</summary>
    public int Height { get; }

    /// <summary>Interleaved B, G, R bytes, row after row.</summary>
    public byte[] Pixels { get; }

    /// <summary>Bytes per row.</summary>
    public int Stride => Width * 3;

    /// <summary>A copy.</summary>
    public BgrImage Clone() => new(Width, Height, Pixels.AsSpan(0, Width * Height * 3).ToArray());

    /// <summary>The rectangle [x0, x1) × [y0, y1) as a new image (numpy's <c>img[y0:y1, x0:x1]</c>, copied).</summary>
    public BgrImage Crop(int x0, int y0, int x1, int y1)
    {
        int w = x1 - x0, h = y1 - y0;
        var o = new BgrImage(w, h, new byte[(w * h * 3) + 1]); // a spare byte: the warps read pixels as four bytes
        for (int y = 0; y < h; y++)
        {
            Pixels.AsSpan(((y0 + y) * Width + x0) * 3, w * 3).CopyTo(o.Pixels.AsSpan(y * w * 3));
        }

        return o;
    }

    /// <summary>
    /// <c>cv2.rotate</c>: turned clockwise by <paramref name="degrees"/> (0, 90, 180 or 270;
    /// <c>ROTATE_90_CLOCKWISE</c>, <c>ROTATE_180</c>, <c>ROTATE_90_COUNTERCLOCKWISE</c>).
    /// </summary>
    public BgrImage RotateClockwise(int degrees)
    {
        int w = Width, h = Height;
        byte[] s = Pixels;
        switch (((degrees % 360) + 360) % 360)
        {
            case 0:
                return Clone();
            case 180:
            {
                var o = new BgrImage(w, h);
                int n = w * h;
                for (int i = 0; i < n; i++)
                {
                    int j = n - 1 - i;
                    o.Pixels[i * 3] = s[j * 3];
                    o.Pixels[(i * 3) + 1] = s[(j * 3) + 1];
                    o.Pixels[(i * 3) + 2] = s[(j * 3) + 2];
                }

                return o;
            }

            case 90:
            {
                // dst(x', y') with dst width h: x' = h - 1 - y, y' = x.
                var o = new BgrImage(h, w);
                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        int d = ((x * h) + (h - 1 - y)) * 3, si = ((y * w) + x) * 3;
                        o.Pixels[d] = s[si];
                        o.Pixels[d + 1] = s[si + 1];
                        o.Pixels[d + 2] = s[si + 2];
                    }
                }

                return o;
            }

            case 270:
            {
                // dst(x', y') with dst width h: x' = y, y' = w - 1 - x.
                var o = new BgrImage(h, w);
                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        int d = (((w - 1 - x) * h) + y) * 3, si = ((y * w) + x) * 3;
                        o.Pixels[d] = s[si];
                        o.Pixels[d + 1] = s[si + 1];
                        o.Pixels[d + 2] = s[si + 2];
                    }
                }

                return o;
            }

            default:
                throw new ArgumentOutOfRangeException(nameof(degrees), degrees, "Only quarter turns.");
        }
    }

    /// <summary>numpy's <c>np.rot90(img)</c>: a quarter turn counter-clockwise.</summary>
    public BgrImage Rot90() => RotateClockwise(270);

    /// <summary>numpy's <c>img[::-1, ::-1]</c> (the same as a half turn).</summary>
    public BgrImage Flip() => RotateClockwise(180);

    /// <summary>Channel <paramref name="c"/> (0 = B, 1 = G, 2 = R) as a gray image.</summary>
    public GrayImage Plane(int c)
    {
        var g = new GrayImage(Width, Height);
        ExtractPlane(c, g.Pixels);
        return g;
    }

    internal void ExtractPlane(int c, byte[] dst)
    {
        int n = Width * Height;
        byte[] s = Pixels;
        for (int i = 0; i < n; i++)
        {
            dst[i] = s[(i * 3) + c];
        }
    }

    /// <summary>Interleaves three planes of the same size.</summary>
    public static BgrImage FromPlanes(GrayImage b, GrayImage g, GrayImage r)
    {
        var o = new BgrImage(b.Width, b.Height);
        int n = b.Width * b.Height;
        byte[] d = o.Pixels, pb = b.Pixels, pg = g.Pixels, pr = r.Pixels;
        for (int i = 0; i < n; i++)
        {
            d[i * 3] = pb[i];
            d[(i * 3) + 1] = pg[i];
            d[(i * 3) + 2] = pr[i];
        }

        return o;
    }

    /// <summary>A gray image with the gray value in all three channels (<c>cvtColor(GRAY2BGR)</c>).</summary>
    public static BgrImage FromGray(GrayImage g)
    {
        var o = new BgrImage(g.Width, g.Height);
        int n = g.Width * g.Height;
        for (int i = 0; i < n; i++)
        {
            byte v = g.Pixels[i];
            o.Pixels[i * 3] = v;
            o.Pixels[(i * 3) + 1] = v;
            o.Pixels[(i * 3) + 2] = v;
        }

        return o;
    }

    /// <summary>
    /// Decodes an encoded image the way <c>cv2.imdecode(buf, IMREAD_COLOR)</c> does: alpha dropped
    /// (not blended), gray replicated into the three channels, the EXIF orientation applied. Null when
    /// the bytes are not an image SkiaSharp reads.
    /// </summary>
    public static BgrImage? Decode(byte[] bytes)
    {
        if (TiffDecoder.IsTiff(bytes))
        {
            List<GrayImage> pages = TiffDecoder.Decode(bytes);
            return pages.Count == 0 ? null : FromGray(pages[0]);
        }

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
                SKCodecResult r = codec.GetPixels(info, (IntPtr)p);
                if (r is not (SKCodecResult.Success or SKCodecResult.IncompleteInput))
                {
                    return null;
                }
            }
        }

        var img = new BgrImage(w, h);
        for (int i = 0; i < w * h; i++)
        {
            img.Pixels[i * 3] = rgba[(i * 4) + 2];
            img.Pixels[(i * 3) + 1] = rgba[(i * 4) + 1];
            img.Pixels[(i * 3) + 2] = rgba[i * 4];
        }

        return codec.EncodedOrigin switch
        {
            SKEncodedOrigin.BottomRight => img.RotateClockwise(180),
            SKEncodedOrigin.RightTop => img.RotateClockwise(90),
            SKEncodedOrigin.LeftBottom => img.RotateClockwise(270),
            SKEncodedOrigin.TopRight => img.FlipHorizontal(),
            SKEncodedOrigin.BottomLeft => img.FlipHorizontal().RotateClockwise(180),
            SKEncodedOrigin.LeftTop => img.FlipHorizontal().RotateClockwise(270),
            SKEncodedOrigin.RightBottom => img.FlipHorizontal().RotateClockwise(90),
            _ => img,
        };
    }

    /// <summary>Reads an image file (<c>cv2.imdecode(np.fromfile(path), IMREAD_COLOR)</c>).</summary>
    public static BgrImage Read(string path) =>
        Decode(File.ReadAllBytes(path)) ?? throw new Pipeline.InputException($"{path}: not a readable image");

    private BgrImage FlipHorizontal()
    {
        var o = new BgrImage(Width, Height);
        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                int d = ((y * Width) + x) * 3, s = ((y * Width) + (Width - 1 - x)) * 3;
                o.Pixels[d] = Pixels[s];
                o.Pixels[d + 1] = Pixels[s + 1];
                o.Pixels[d + 2] = Pixels[s + 2];
            }
        }

        return o;
    }
}
