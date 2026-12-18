namespace MynaOcr.Imaging;

public static partial class Cv
{
    /// <summary>
    /// <c>cv2.warpAffine(src, M, (w, h), flags=INTER_LINEAR, borderMode=BORDER_REPLICATE | BORDER_CONSTANT)</c> on an
    /// 8-bit image as OpenCV 4.14 computes it (the wheel's IPP warp is disabled for 8-bit as inexact): the forward
    /// matrix is inverted in double; each row's origin is <c>cvRound((M1·y + M2)·1024) + 16</c>, each column's step
    /// <c>cvRound(M0·x·1024)</c>; their sum shifted right by 5 is the source position in 1/32 pixel, and the pixel is
    /// <c>remap</c>'s fixed-point bilinear blend of it (<c>WarpAffineInvoker</c>, <c>warpAffineBlockline</c>,
    /// <c>remapBilinear</c>). This is not <see cref="CvWarp"/>'s float kernel (OpenCV 5's), which the 4.14 wheel does not use.
    /// </summary>
    public static GrayImage WarpAffineLinear(GrayImage src, double[] forward, int dstWidth, int dstHeight, bool replicate, byte borderValue)
    {
        double[] m = CvWarp.Invert(forward);
        const int AbBits = 10, AbScale = 1 << AbBits, RoundDelta = AbScale / InterTabSize / 2;
        var adelta = new int[dstWidth];
        var bdelta = new int[dstWidth];
        for (int x = 0; x < dstWidth; x++)
        {
            adelta[x] = RoundHalfEven(m[0] * x * AbScale);
            bdelta[x] = RoundHalfEven(m[3] * x * AbScale);
        }

        int sw = src.Width, sh = src.Height;
        uint width1 = (uint)Math.Max(sw - 1, 0), height1 = (uint)Math.Max(sh - 1, 0);
        byte[] s = src.Pixels;
        var dst = new GrayImage(dstWidth, dstHeight);
        byte[] d = dst.Pixels;
        Core.Parallelism.For(dstHeight, (long)dstWidth * dstHeight * 8, (y0, y1) =>
        {
            for (int y = y0; y < y1; y++)
            {
                double fx = (m[1] * y) + m[2], fy = (m[4] * y) + m[5];
                int x0 = RoundHalfEven(fx * AbScale) + RoundDelta;
                int yy0 = RoundHalfEven(fy * AbScale) + RoundDelta;
                int ro = y * dstWidth;
                for (int x = 0; x < dstWidth; x++)
                {
                    int px = (x0 + adelta[x]) >> (AbBits - InterBits);
                    int py = (yy0 + bdelta[x]) >> (AbBits - InterBits);
                    int sx = SaturateShort(px >> InterBits), sy = SaturateShort(py >> InterBits);
                    int a = ((py & (InterTabSize - 1)) * InterTabSize) + (px & (InterTabSize - 1));
                    int w0 = BilinearTab[a * 4], w1 = BilinearTab[(a * 4) + 1], w2 = BilinearTab[(a * 4) + 2], w3 = BilinearTab[(a * 4) + 3];
                    int v;
                    if ((uint)sx < width1 && (uint)sy < height1)
                    {
                        int o = (sy * sw) + sx;
                        v = (s[o] * w0) + (s[o + 1] * w1) + (s[o + sw] * w2) + (s[o + sw + 1] * w3);
                    }
                    else if (replicate)
                    {
                        int sx0 = ClipIndex(sx, sw), sx1 = ClipIndex(sx + 1, sw), sy0 = ClipIndex(sy, sh), sy1 = ClipIndex(sy + 1, sh);
                        v = (s[(sy0 * sw) + sx0] * w0) + (s[(sy0 * sw) + sx1] * w1) + (s[(sy1 * sw) + sx0] * w2) + (s[(sy1 * sw) + sx1] * w3);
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
                        v = ((x0In && y0In ? s[(sy * sw) + sx] : borderValue) * w0)
                            + ((x1In && y0In ? s[(sy * sw) + sx + 1] : borderValue) * w1)
                            + ((x0In && y1In ? s[((sy + 1) * sw) + sx] : borderValue) * w2)
                            + ((x1In && y1In ? s[((sy + 1) * sw) + sx + 1] : borderValue) * w3);
                    }

                    d[ro + x] = SaturateU8((v + (1 << (RemapCoefBits - 1))) >> RemapCoefBits);
                }
            }
        });
        return dst;
    }

    /// <summary>OpenCV's <c>clip(x, 0, n)</c> in <c>remapBilinear</c>: <c>x &lt; 0 ? 0 : x &gt;= n ? n − 1 : x</c>.</summary>
    private static int ClipIndex(int x, int n) => x >= 0 ? (x < n ? x : n - 1) : 0;
}
