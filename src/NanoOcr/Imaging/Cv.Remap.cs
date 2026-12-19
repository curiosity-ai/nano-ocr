namespace NanoOcr.Imaging;

public static partial class Cv
{
    private const int InterBits = 5;
    private const int InterTabSize = 1 << InterBits;
    private const int RemapCoefBits = 15;
    private const int RemapCoefScale = 1 << RemapCoefBits;

    private static readonly short[] BilinearTab = BuildBilinearTab();

    /// <summary>
    /// <c>cv2.remap(src, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=v)</c> for an 8-bit
    /// image with float32 maps (<c>mapx</c>, <c>mapy</c>: <c>rows × cols</c>, row-major). OpenCV's
    /// <c>RemapInvoker</c> + <c>remapBilinear&lt;FixedPtCast&lt;int, uchar, 15&gt;&gt;</c>: each coordinate becomes
    /// <c>cvRound(v·32)</c> (an integer part and a 5-bit fraction), the four taps are weighted by the 15-bit
    /// <c>BilinearTab_i</c> entry of that fraction pair, and a tap outside the image reads the border value (a pixel
    /// whose four taps are all outside is the border value).
    /// </summary>
    public static GrayImage Remap(GrayImage src, ReadOnlySpan<float> mapx, ReadOnlySpan<float> mapy, int cols, int rows, byte borderValue)
    {
        if (mapx.Length < cols * rows || mapy.Length < cols * rows)
        {
            throw new ArgumentException("maps are smaller than the output");
        }

        var dst = new GrayImage(cols, rows);
        int sw = src.Width, sh = src.Height;
        byte[] s = src.Pixels, d = dst.Pixels;
        uint width1 = (uint)Math.Max(sw - 1, 0), height1 = (uint)Math.Max(sh - 1, 0);
        int cval = borderValue;
        for (int y = 0; y < rows; y++)
        {
            int ro = y * cols;
            for (int x = 0; x < cols; x++)
            {
                int ix = RoundHalfEven(mapx[ro + x] * (float)InterTabSize);
                int iy = RoundHalfEven(mapy[ro + x] * (float)InterTabSize);
                int a = ((iy & (InterTabSize - 1)) * InterTabSize) + (ix & (InterTabSize - 1));
                int sx = SaturateShort(ix >> InterBits), sy = SaturateShort(iy >> InterBits);
                int w0 = BilinearTab[a * 4], w1 = BilinearTab[(a * 4) + 1], w2 = BilinearTab[(a * 4) + 2], w3 = BilinearTab[(a * 4) + 3];
                int v;
                if ((uint)sx < width1 && (uint)sy < height1)
                {
                    int o = (sy * sw) + sx;
                    v = (s[o] * w0) + (s[o + 1] * w1) + (s[o + sw] * w2) + (s[o + sw + 1] * w3);
                }
                else if (sx >= sw || sx + 1 < 0 || sy >= sh || sy + 1 < 0)
                {
                    d[ro + x] = borderValue;
                    continue;
                }
                else
                {
                    bool x0In = (uint)sx < (uint)sw, x1In = (uint)(sx + 1) < (uint)sw;
                    bool y0In = (uint)sy < (uint)sh, y1In = (uint)(sy + 1) < (uint)sh;
                    int p0 = x0In && y0In ? s[(sy * sw) + sx] : cval;
                    int p1 = x1In && y0In ? s[(sy * sw) + sx + 1] : cval;
                    int p2 = x0In && y1In ? s[((sy + 1) * sw) + sx] : cval;
                    int p3 = x1In && y1In ? s[((sy + 1) * sw) + sx + 1] : cval;
                    v = (p0 * w0) + (p1 * w1) + (p2 * w2) + (p3 * w3);
                }

                d[ro + x] = SaturateU8((v + (1 << (RemapCoefBits - 1))) >> RemapCoefBits);
            }
        }

        return dst;
    }

    /// <summary>
    /// <see cref="Remap"/> for the maps <c>mapx[r, i] = xs[i]</c>, <c>mapy[r, i] = yc[i] + (r − half)</c> (float32), with
    /// <c>crop.straighten</c>'s strip, where every <c>xs[i]</c> is a whole number (otherwise the maps are built and
    /// <see cref="Remap"/> runs). A whole x has no fraction, so the right-hand taps
    /// weigh nothing and each pixel is the column's two vertical taps — the same sums <see cref="Remap"/> forms, without
    /// building the maps.
    /// </summary>
    public static GrayImage RemapWholeColumns(GrayImage src, ReadOnlySpan<float> xs, ReadOnlySpan<float> yc, int half, byte borderValue)
    {
        int cols = xs.Length, rows = (2 * half) + 1;
        var dst = new GrayImage(cols, rows);
        int sw = src.Width, sh = src.Height;
        byte[] s = src.Pixels, d = dst.Pixels;
        uint width1 = (uint)Math.Max(sw - 1, 0), height1 = (uint)Math.Max(sh - 1, 0);
        int cval = borderValue;
        Span<int> sxs = cols <= 4096 ? stackalloc int[cols] : new int[cols];
        for (int i = 0; i < cols; i++)
        {
            int ix = RoundHalfEven(xs[i] * (float)InterTabSize);
            if ((ix & (InterTabSize - 1)) != 0) return RemapGrid(src, xs, yc, half, borderValue);
            sxs[i] = SaturateShort(ix >> InterBits);
        }

        for (int y = 0; y < rows; y++)
        {
            float dy = -half + y;
            int ro = y * cols;
            for (int x = 0; x < cols; x++)
            {
                int iy = RoundHalfEven((yc[x] + dy) * (float)InterTabSize);
                int a = (iy & (InterTabSize - 1)) * InterTabSize;   // the x fraction is 0: w1 = w3 = 0
                int sx = sxs[x], sy = SaturateShort(iy >> InterBits);
                int w0 = BilinearTab[a * 4], w2 = BilinearTab[(a * 4) + 2];
                int v;
                if ((uint)sx < width1 && (uint)sy < height1)
                {
                    int o = (sy * sw) + sx;
                    v = (s[o] * w0) + (s[o + sw] * w2);
                }
                else if (sx >= sw || sx + 1 < 0 || sy >= sh || sy + 1 < 0)
                {
                    d[ro + x] = borderValue;
                    continue;
                }
                else
                {
                    bool x0In = (uint)sx < (uint)sw;
                    bool y0In = (uint)sy < (uint)sh, y1In = (uint)(sy + 1) < (uint)sh;
                    int p0 = x0In && y0In ? s[(sy * sw) + sx] : cval;
                    int p2 = x0In && y1In ? s[((sy + 1) * sw) + sx] : cval;
                    v = (p0 * w0) + (p2 * w2);
                }

                d[ro + x] = SaturateU8((v + (1 << (RemapCoefBits - 1))) >> RemapCoefBits);
            }
        }

        return dst;
    }

    /// <summary>The same maps built in full, through <see cref="Remap"/>.</summary>
    private static GrayImage RemapGrid(GrayImage src, ReadOnlySpan<float> xs, ReadOnlySpan<float> yc, int half, byte borderValue)
    {
        int n = xs.Length, rows = (2 * half) + 1;
        var mapx = new float[rows * n];
        var mapy = new float[rows * n];
        for (int r = 0; r < rows; r++)
        {
            float dy = -half + r;
            for (int i = 0; i < n; i++)
            {
                mapx[(r * n) + i] = xs[i];
                mapy[(r * n) + i] = yc[i] + dy;
            }
        }

        return Remap(src, mapx, mapy, n, rows, borderValue);
    }

    private static byte SaturateU8(int v) => (byte)Math.Clamp(v, 0, 255);

    private static int SaturateShort(int v) => Math.Clamp(v, short.MinValue, short.MaxValue);

    /// <summary><c>cvRound(float)</c>: round half to even (saturated to int).</summary>
    internal static int RoundHalfEven(float v)
    {
        if (float.IsNaN(v))
        {
            return int.MinValue;
        }

        float r = MathF.Round(v, MidpointRounding.ToEven);
        return r >= 2147483648f ? int.MinValue : r < -2147483648f ? int.MinValue : (int)r;
    }

    /// <summary><c>cvRound(double)</c>: round half to even.</summary>
    internal static int RoundHalfEven(double v) => (int)Math.Round(v, MidpointRounding.ToEven);

    /// <summary><c>initInterTab2D(INTER_LINEAR, fixpt=true)</c>: <c>BilinearTab_i[32·32][2][2]</c>.</summary>
    private static short[] BuildBilinearTab()
    {
        var tab1 = new float[InterTabSize * 2];
        float scale = 1f / InterTabSize;
        for (int i = 0; i < InterTabSize; i++)
        {
            float x = i * scale;
            tab1[i * 2] = 1f - x;
            tab1[(i * 2) + 1] = x;
        }

        var itab = new short[InterTabSize * InterTabSize * 4];
        for (int i = 0; i < InterTabSize; i++)
        {
            for (int j = 0; j < InterTabSize; j++)
            {
                int o = ((i * InterTabSize) + j) * 4;
                int isum = 0;
                for (int k1 = 0; k1 < 2; k1++)
                {
                    float vy = tab1[(i * 2) + k1];
                    for (int k2 = 0; k2 < 2; k2++)
                    {
                        float v = vy * tab1[(j * 2) + k2];
                        short q = (short)Math.Clamp(RoundHalfEven(v * RemapCoefScale), short.MinValue, short.MaxValue);
                        itab[o + (k1 * 2) + k2] = q;
                        isum += q;
                    }
                }

                // Bilinear weights at 1/32 steps are multiples of 2^-10, so the 15-bit products are exact and
                // always sum to 2^15: OpenCV's rounding correction never fires for this table.
                System.Diagnostics.Debug.Assert(isum == RemapCoefScale);
            }
        }

        return itab;
    }
}
