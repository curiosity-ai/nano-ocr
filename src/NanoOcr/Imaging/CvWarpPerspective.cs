namespace NanoOcr.Imaging;

/// <summary>
/// <c>cv2.warpPerspective(src, M, (w, h), flags, borderMode=BORDER_REPLICATE)</c> on a BGR image,
/// for <c>INTER_LINEAR</c> and <c>INTER_CUBIC</c>, as the OpenCV 5.1 wheels compute it.
/// </summary>
/// <remarks>
/// <para>Both start from <c>invert(M)</c> (<see cref="CvGeometry.Invert3x3"/>), the map from an
/// output pixel to its source position.</para>
/// <para><b>Linear</b> goes to Intel IPP (<c>hal/ipp/src/warp_ipp.cpp</c>, enabled for 8-bit
/// colour images in the wheels), whose kernel is closed. Its arithmetic was measured against
/// <c>cv2</c> on 11 million bytes of random crops (<c>tools/reference/dump_sumo.py --what imaging</c>
/// pins it): the source position is computed in double, <c>(m0·x + m1·y + m2) / (m6·x + m7·y + m8)</c>,
/// and narrowed to float; a pixel whose four taps are inside the image takes its weights from the
/// float position, one whose taps leave it takes them from the double position and clamps the taps
/// (replicate); the blend is vertical first, <c>v0 = fma(ay, p10 − p00, p00)</c>,
/// <c>v1 = fma(ay, p11 − p01, p01)</c>, then <c>fma(ax, v1 − v0, v0)</c>, rounded half to even.
/// OpenCV's own vector kernel (blend horizontal first) differs from it on ~0.005% of bytes.</para>
/// <para><b>Cubic</b> is OpenCV's own <c>genericWarp</c> (<c>imgwarp.cpp</c>) with the AVX2 build of
/// <c>bicubicVec</c> (<c>warp_kernels.simd.hpp</c>): the map narrowed to float, the row terms
/// <c>y·m1 + m2</c> in float, the position <c>float((m_x + m0·x)·(1 / (m_z + m6·x)))</c> in double,
/// Keys weights with A = −0.75 (<c>w1</c> by two fused multiply-adds), each source row reduced by a
/// chain of fused multiply-adds and the rows accumulated the same way, rounded half to even and
/// saturated.</para>
/// </remarks>
public static class CvWarpPerspective
{
    /// <summary>Linear (IPP) warp of <paramref name="src"/> by the forward map <paramref name="m"/> to a <paramref name="width"/> × <paramref name="height"/> image.</summary>
    public static BgrImage Linear(BgrImage src, ReadOnlySpan<double> m, int width, int height)
    {
        double[] mi = CvGeometry.Invert3x3(m);
        int sw = src.Width, sh = src.Height;
        byte[] s = src.Pixels;
        var dst = new BgrImage(width, height);
        byte[] d = dst.Pixels;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double w = (mi[6] * x) + (mi[7] * y) + mi[8];
                double xd = ((mi[0] * x) + (mi[1] * y) + mi[2]) / w;
                double yd = ((mi[3] * x) + (mi[4] * y) + mi[5]) / w;
                float xf = (float)xd, yf = (float)yd;
                int ix = (int)MathF.Floor(xf), iy = (int)MathF.Floor(yf);
                float ax, ay;
                int o00, o01, o10, o11;
                if (ix >= 0 && iy >= 0 && ix + 1 < sw && iy + 1 < sh)
                {
                    ax = xf - ix;
                    ay = yf - iy;
                    o00 = ((iy * sw) + ix) * 3;
                    o01 = o00 + 3;
                    o10 = o00 + (sw * 3);
                    o11 = o10 + 3;
                }
                else
                {
                    double fx = Math.Floor(xd), fy = Math.Floor(yd);
                    ax = (float)(xd - fx);
                    ay = (float)(yd - fy);
                    int jx = ClampToInt(fx), jy = ClampToInt(fy);
                    int x0 = Math.Clamp(jx, 0, sw - 1), x1 = Math.Clamp(jx + 1, 0, sw - 1);
                    int y0 = Math.Clamp(jy, 0, sh - 1), y1 = Math.Clamp(jy + 1, 0, sh - 1);
                    o00 = ((y0 * sw) + x0) * 3;
                    o01 = ((y0 * sw) + x1) * 3;
                    o10 = ((y1 * sw) + x0) * 3;
                    o11 = ((y1 * sw) + x1) * 3;
                }

                int od = ((y * width) + x) * 3;
                for (int c = 0; c < 3; c++)
                {
                    float p00 = s[o00 + c], p01 = s[o01 + c], p10 = s[o10 + c], p11 = s[o11 + c];
                    float v0 = MathF.FusedMultiplyAdd(ay, p10 - p00, p00);
                    float v1 = MathF.FusedMultiplyAdd(ay, p11 - p01, p01);
                    d[od + c] = CvResize.SaturateByte(MathF.FusedMultiplyAdd(ax, v1 - v0, v0));
                }
            }
        }

        return dst;
    }

    private static int ClampToInt(double v) => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v;

    /// <summary>Cubic (OpenCV <c>genericWarp</c>) warp of <paramref name="src"/> by the forward map <paramref name="m"/>.</summary>
    public static BgrImage Cubic(BgrImage src, ReadOnlySpan<double> m, int width, int height)
    {
        double[] mi = CvGeometry.Invert3x3(m);
        var mf = new float[9];
        for (int i = 0; i < 9; i++)
        {
            mf[i] = (float)mi[i];
        }

        int sw = src.Width, sh = src.Height;
        byte[] s = src.Pixels;
        int bigw = Math.Max(sw, 16), bigh = Math.Max(sh, 16);
        float minx = -bigw, maxx = bigw * 2, miny = -bigh, maxy = bigh * 2;
        const float A = -0.75f;
        var dst = new BgrImage(width, height);
        byte[] d = dst.Pixels;
        Span<int> xo = stackalloc int[4];
        Span<float> wx = stackalloc float[4];
        Span<float> wy = stackalloc float[4];
        for (int y = 0; y < height; y++)
        {
            float mx = ((float)y * mf[1]) + mf[2];
            float my = ((float)y * mf[4]) + mf[5];
            float mz = ((float)y * mf[7]) + mf[8];
            for (int x = 0; x < width; x++)
            {
                double xf = x;
                double invz = 1.0 / (mz + (mf[6] * xf));
                float xs = (float)((mx + (mf[0] * xf)) * invz);
                float ys = (float)((my + (mf[3] * xf)) * invz);
                float vx = Math.Min(Math.Max(xs, minx), maxx);
                float vy = Math.Min(Math.Max(ys, miny), maxy);
                int ix = (int)MathF.Floor(vx), iy = (int)MathF.Floor(vy);
                Weights(vx - ix, A, wx);
                Weights(vy - iy, A, wy);
                ix--;
                iy--;
                for (int k = 0; k < 4; k++)
                {
                    xo[k] = Math.Clamp(ix + k, 0, sw - 1) * 3;
                }

                int od = ((y * width) + x) * 3;
                for (int c = 0; c < 3; c++)
                {
                    float acc = 0;
                    for (int r = 0; r < 4; r++)
                    {
                        int row = Math.Clamp(iy + r, 0, sh - 1) * sw * 3;
                        float v0 = s[row + xo[0] + c], v1 = s[row + xo[1] + c], v2 = s[row + xo[2] + c], v3 = s[row + xo[3] + c];
                        float sum = MathF.FusedMultiplyAdd(v1, wx[1], v0 * wx[0]);
                        sum = MathF.FusedMultiplyAdd(v2, wx[2], sum);
                        sum = MathF.FusedMultiplyAdd(v3, wx[3], sum);
                        acc = MathF.FusedMultiplyAdd(sum, wy[r], acc);
                    }

                    d[od + c] = CvResize.SaturateByte(acc);
                }
            }
        }

        return dst;
    }

    /// <summary>The vector <c>bicubicWeights</c> (Keys, parameter <paramref name="a"/>).</summary>
    private static void Weights(float alpha, float a, Span<float> w)
    {
        float a2 = alpha * alpha;
        float b = 1f - alpha;
        float b2 = b * b;
        w[0] = a * (alpha * b2);
        w[3] = a * (a2 * b);
        w[1] = MathF.FusedMultiplyAdd(a2, MathF.FusedMultiplyAdd(a + 2f, alpha, -(a + 3f)), 1f);
        w[2] = 1f - w[0] - w[1] - w[3];
    }
}
