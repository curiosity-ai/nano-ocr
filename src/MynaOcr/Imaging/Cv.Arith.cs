namespace MynaOcr.Imaging;

public static partial class Cv
{
    /// <summary><c>cv2.add(src, value)</c> for an 8-bit image and an integer scalar: saturating.</summary>
    public static GrayImage Add(GrayImage src, int value)
    {
        var dst = new GrayImage(src.Width, src.Height);
        ReadOnlySpan<byte> s = src.Pixels.AsSpan(0, src.Width * src.Height);
        for (int i = 0; i < s.Length; i++)
        {
            dst.Pixels[i] = SaturateU8(s[i] + value);
        }

        return dst;
    }

    /// <summary><c>cv2.compare(a, b, cv2.CMP_LT)</c>: 255 where <c>a &lt; b</c>, else 0.</summary>
    public static GrayImage CompareLess(GrayImage a, GrayImage b)
    {
        var dst = new GrayImage(a.Width, a.Height);
        int n = a.Width * a.Height;
        for (int i = 0; i < n; i++)
        {
            dst.Pixels[i] = a.Pixels[i] < b.Pixels[i] ? (byte)255 : (byte)0;
        }

        return dst;
    }

    /// <summary>
    /// <c>cv2.compare(a, value, cv2.CMP_LT)</c> with a scalar: 255 where <c>a &lt; value</c>. OpenCV rounds a
    /// non-integer scalar for 8-bit input so that the comparison keeps its meaning; comparing in double is the same.
    /// </summary>
    public static GrayImage CompareLess(GrayImage a, double value)
    {
        var dst = new GrayImage(a.Width, a.Height);
        int n = a.Width * a.Height;
        for (int i = 0; i < n; i++)
        {
            dst.Pixels[i] = a.Pixels[i] < value ? (byte)255 : (byte)0;
        }

        return dst;
    }

    /// <summary><c>cv2.bitwise_or(a, b)</c>.</summary>
    public static GrayImage BitwiseOr(GrayImage a, GrayImage b) => Bitwise(a, b, static (x, y) => (byte)(x | y));

    /// <summary><c>cv2.bitwise_and(a, b)</c>.</summary>
    public static GrayImage BitwiseAnd(GrayImage a, GrayImage b) => Bitwise(a, b, static (x, y) => (byte)(x & y));

    /// <summary><c>cv2.bitwise_not(a)</c>.</summary>
    public static GrayImage BitwiseNot(GrayImage a) => Bitwise(a, a, static (x, _) => (byte)~x);

    private static GrayImage Bitwise(GrayImage a, GrayImage b, Func<byte, byte, byte> op)
    {
        var dst = new GrayImage(a.Width, a.Height);
        int n = a.Width * a.Height;
        for (int i = 0; i < n; i++)
        {
            dst.Pixels[i] = op(a.Pixels[i], b.Pixels[i]);
        }

        return dst;
    }

    /// <summary>
    /// <c>cv2.divide(a, b, scale=s)</c> on 8-bit images: <c>b ≠ 0 ? saturate(round_half_even((float)s·a / b)) : 0</c>,
    /// in float (OpenCV's <c>op_div_scale</c>: the scale narrowed to float, multiplied, then divided).
    /// </summary>
    public static GrayImage Divide(GrayImage a, GrayImage b, double scale)
    {
        float fs = (float)scale;
        var dst = new GrayImage(a.Width, a.Height);
        int n = a.Width * a.Height;
        for (int i = 0; i < n; i++)
        {
            int den = b.Pixels[i];
            dst.Pixels[i] = den == 0 ? (byte)0 : SaturateU8(RoundHalfEven(fs * a.Pixels[i] / den));
        }

        return dst;
    }

    /// <summary>
    /// <c>cv2.cvtColor(img, COLOR_RGB2GRAY)</c> (or <c>BGR2GRAY</c> with <paramref name="bgr"/>) for 8-bit
    /// interleaved 3- or 4-channel pixels: OpenCV 4.x's <c>RGB2Gray&lt;uchar&gt;</c>, 15-bit fixed point
    /// (9798 R + 19235 G + 3735 B + 2^14) ≫ 15.
    /// </summary>
    public static GrayImage CvtColorToGray(ReadOnlySpan<byte> pixels, int width, int height, int channels, bool bgr)
    {
        var dst = new GrayImage(width, height);
        int ri = bgr ? 2 : 0, bi = bgr ? 0 : 2;
        for (int i = 0; i < width * height; i++)
        {
            int o = i * channels;
            int r = pixels[o + ri], g = pixels[o + 1], b = pixels[o + bi];
            dst.Pixels[i] = (byte)(((r * 9798) + (g * 19235) + (b * 3735) + 16384) >> 15);
        }

        return dst;
    }
}
