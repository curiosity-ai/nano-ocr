namespace MynaOcr.Imaging;

/// <summary>Threshold types of <see cref="Cv.Threshold"/>.</summary>
public enum ThresholdType
{
    /// <summary><c>cv2.THRESH_BINARY</c>: <c>src &gt; t ? maxval : 0</c>.</summary>
    Binary,

    /// <summary><c>cv2.THRESH_BINARY_INV</c>: <c>src &gt; t ? 0 : maxval</c>.</summary>
    BinaryInv,
}

public static partial class Cv
{
    /// <summary>
    /// <c>cv2.threshold(src, thresh, maxval, type [+ THRESH_OTSU])</c> on an 8-bit image: (the threshold used, the
    /// binary image). With <paramref name="otsu"/> the threshold is OpenCV's <c>getThreshVal_Otsu</c> (the wheel's IPP
    /// variant gives the same values; pinned by the fixtures) and <paramref name="thresh"/> is ignored; otherwise it is
    /// <c>floor(thresh)</c>, as OpenCV does for 8-bit input.
    /// </summary>
    public static (double Thresh, GrayImage Dst) Threshold(GrayImage src, double thresh, double maxval, ThresholdType type, bool otsu = false)
    {
        if (otsu)
        {
            thresh = OtsuThreshold(src.Pixels.AsSpan(0, src.Width * src.Height));
        }

        int it = (int)Math.Floor(thresh);
        int imax = RoundHalfEven(maxval);
        byte hi = (byte)Math.Clamp(imax, 0, 255);
        var dst = new GrayImage(src.Width, src.Height);
        ReadOnlySpan<byte> s = src.Pixels.AsSpan(0, src.Width * src.Height);
        Span<byte> d = dst.Pixels;
        for (int i = 0; i < s.Length; i++)
        {
            bool above = s[i] > it;
            d[i] = (type == ThresholdType.Binary) == above ? hi : (byte)0;
        }

        return (otsu ? thresh : it, dst);
    }

    /// <summary>OpenCV's <c>getThreshVal_Otsu&lt;uchar&gt;</c> (the between-class variance in double, first maximum).</summary>
    public static double OtsuThreshold(ReadOnlySpan<byte> pixels)
    {
        Span<int> h = stackalloc int[256];
        h.Clear();
        foreach (byte v in pixels)
        {
            h[v]++;
        }

        const double FltEpsilon = 1.1920928955078125e-07;
        double mu = 0, scale = 1.0 / pixels.Length;
        for (int i = 0; i < 256; i++)
        {
            mu += i * (double)h[i];
        }

        mu *= scale;
        double mu1 = 0, q1 = 0, maxSigma = 0, maxVal = 0;
        for (int i = 0; i < 256; i++)
        {
            double pi = h[i] * scale;
            mu1 *= q1;
            q1 += pi;
            double q2 = 1.0 - q1;
            if (Math.Min(q1, q2) < FltEpsilon || Math.Max(q1, q2) > 1.0 - FltEpsilon)
            {
                continue;
            }

            mu1 = (mu1 + (i * pi)) / q1;
            double mu2 = (mu - (q1 * mu1)) / q2;
            double sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
            if (sigma > maxSigma)
            {
                maxSigma = sigma;
                maxVal = i;
            }
        }

        return maxVal;
    }

    /// <summary>OpenCV's <c>borderInterpolate(p, len, BORDER_REFLECT_101)</c>.</summary>
    internal static int Reflect101(int p, int len)
    {
        if ((uint)p < (uint)len)
        {
            return p;
        }

        if (len == 1)
        {
            return 0;
        }

        do
        {
            p = p < 0 ? -p : len - 1 - (p - len) - 1;
        }
        while ((uint)p >= (uint)len);
        return p;
    }

    /// <summary>
    /// <c>cv2.blur(src, (kw, kh))</c> on an 8-bit image (normalized box filter, centred anchor, BORDER_REFLECT_101).
    /// OpenCV's <c>RowSum</c> / <c>ColumnSum&lt;int, uchar&gt;</c> for kernels over 256 taps (and
    /// <c>ColumnSum&lt;ushort, uchar&gt;</c> below, which rounds the same way): the window sum times <c>1/(kw·kh)</c>,
    /// rounded half to even — in float on the SIMD lanes (every column below <c>8·⌊w/8⌋</c>) and in double on the
    /// scalar tail.
    /// </summary>
    public static GrayImage Blur(GrayImage src, int kw, int kh)
    {
        int w = src.Width, h = src.Height;
        int ax = kw / 2, ay = kh / 2;
        byte[] s = src.Pixels;
        var rows = new int[w * h];
        var xi = new int[w + kw];
        for (int i = 0; i < w + kw - 1; i++)
        {
            xi[i] = Reflect101(i - ax, w);
        }

        for (int y = 0; y < h; y++)
        {
            int ro = y * w;
            int acc = 0;
            for (int k = 0; k < kw; k++)
            {
                acc += s[ro + xi[k]];
            }

            rows[ro] = acc;
            for (int x = 1; x < w; x++)
            {
                acc += s[ro + xi[x + kw - 1]] - s[ro + xi[x - 1]];
                rows[ro + x] = acc;
            }
        }

        var yi = new int[h + kh];
        for (int i = 0; i < h + kh - 1; i++)
        {
            yi[i] = Reflect101(i - ay, h);
        }

        double scale = 1.0 / (kw * kh);
        float fscale = (float)scale;
        int vecEnd = w / 8 * 8;
        var dst = new GrayImage(w, h);
        byte[] d = dst.Pixels;
        var sum = new int[w];
        for (int k = 0; k < kh; k++)
        {
            int ro = yi[k] * w;
            for (int x = 0; x < w; x++)
            {
                sum[x] += rows[ro + x];
            }
        }

        for (int y = 0; y < h; y++)
        {
            if (y > 0)
            {
                int add = yi[y + kh - 1] * w, sub = yi[y - 1] * w;
                // sum += rows[add] - rows[sub] (integer, so the order does not matter)
                System.Numerics.Tensors.TensorPrimitives.Add(sum, rows.AsSpan(add, w), sum);
                System.Numerics.Tensors.TensorPrimitives.Subtract(sum, rows.AsSpan(sub, w), sum);
            }

            int o = y * w;
            int x0 = 0;
            if (System.Runtime.Intrinsics.Vector256.IsHardwareAccelerated)
            {
                var vs = System.Runtime.Intrinsics.Vector256.Create(fscale);
                for (; x0 + 8 <= vecEnd; x0 += 8)
                {
                    var v = System.Runtime.Intrinsics.Vector256.ConvertToSingle(System.Runtime.Intrinsics.Vector256.Create(sum.AsSpan(x0, 8))) * vs;
                    var r = System.Runtime.Intrinsics.Vector256.ConvertToInt32(System.Runtime.Intrinsics.Vector256.Round(v));
                    for (int j = 0; j < 8; j++) d[o + x0 + j] = SaturateU8(r[j]);
                }
            }

            for (int x = x0; x < vecEnd; x++)
            {
                d[o + x] = SaturateU8(RoundHalfEven(sum[x] * fscale));
            }

            for (int x = vecEnd; x < w; x++)
            {
                d[o + x] = SaturateU8(RoundHalfEven(sum[x] * scale));
            }
        }

        return dst;
    }

    /// <summary>
    /// <c>cv2.medianBlur(src, k)</c> on an 8-bit image: the median (rank <c>k²/2</c>) of each <c>k × k</c> window,
    /// borders replicated (OpenCV's <c>medianBlur_8u_O1</c> / <c>_Om</c> / sorting networks all compute exactly this).
    /// </summary>
    public static GrayImage MedianBlur(GrayImage src, int k)
    {
        if (k <= 1)
        {
            return src.Clone();
        }

        int w = src.Width, h = src.Height, r = k / 2, rank = k * k / 2;
        byte[] s = src.Pixels;
        var dst = new GrayImage(w, h);
        Span<int> hist = stackalloc int[256];
        for (int y = 0; y < h; y++)
        {
            hist.Clear();
            for (int dy = -r; dy <= r; dy++)
            {
                int ro = Math.Clamp(y + dy, 0, h - 1) * w;
                for (int dx = -r; dx <= r; dx++)
                {
                    hist[s[ro + Math.Clamp(dx, 0, w - 1)]]++;
                }
            }

            for (int x = 0; x < w; x++)
            {
                if (x > 0)
                {
                    int xo = Math.Clamp(x - r - 1, 0, w - 1), xn = Math.Clamp(x + r, 0, w - 1);
                    for (int dy = -r; dy <= r; dy++)
                    {
                        int ro = Math.Clamp(y + dy, 0, h - 1) * w;
                        hist[s[ro + xo]]--;
                        hist[s[ro + xn]]++;
                    }
                }

                int c = 0, v = 0;
                for (; v < 256; v++)
                {
                    c += hist[v];
                    if (c > rank)
                    {
                        break;
                    }
                }

                dst.Pixels[(y * w) + x] = (byte)v;
            }
        }

        return dst;
    }
}
