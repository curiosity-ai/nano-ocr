using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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
    public static unsafe BgrImage Linear(BgrImage src, ReadOnlySpan<double> m, int width, int height)
    {
        double[] mi = CvGeometry.Invert3x3(m);
        int sw = src.Width, sh = src.Height;
        byte[] s = Padded(src);
        var dst = new BgrImage(width, height);
        fixed (byte* sp = s, dp = dst.Pixels)
        {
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

                    // B, G, R in three lanes (the fourth is the next byte, ignored): each lane is the scalar chain.
                    Vector128<float> p00 = Load(sp + o00), p01 = Load(sp + o01), p10 = Load(sp + o10), p11 = Load(sp + o11);
                    Vector128<float> vay = Vector128.Create(ay);
                    Vector128<float> v0 = Vector128.FusedMultiplyAdd(vay, p10 - p00, p00);
                    Vector128<float> v1 = Vector128.FusedMultiplyAdd(vay, p11 - p01, p01);
                    Store3(Vector128.FusedMultiplyAdd(Vector128.Create(ax), v1 - v0, v0), dp + (((y * width) + x) * 3));
                }
            }
        }

        return dst;
    }

    private static int ClampToInt(double v) => v < int.MinValue ? int.MinValue : v > int.MaxValue ? int.MaxValue : (int)v;

    /// <summary>The pixels with one spare byte after them, so every pixel can be read as four bytes.</summary>
    private static byte[] Padded(BgrImage src)
    {
        int n = src.Width * src.Height * 3;
        if (src.Pixels.Length > n)
        {
            return src.Pixels;
        }

        var p = new byte[n + 1];
        src.Pixels.AsSpan(0, n).CopyTo(p);
        return p;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector128<float> Load(byte* p) =>
        Vector128.ConvertToSingle(Vector128.WidenLower(Vector128.WidenLower(Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<uint>(p)).AsByte())).AsInt32());

    /// <summary>Rounds half to even, saturates, and writes the first three lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Store3(Vector128<float> v, byte* d)
    {
        Vector128<int> r = Vector128.Clamp(Vector128.ConvertToInt32(Vector128.Round(v)), Vector128<int>.Zero, Vector128.Create(255));
        d[0] = (byte)r.GetElement(0);
        d[1] = (byte)r.GetElement(1);
        d[2] = (byte)r.GetElement(2);
    }

    /// <summary>Cubic (OpenCV <c>genericWarp</c>) warp of <paramref name="src"/> by the forward map <paramref name="m"/>.</summary>
    public static unsafe BgrImage Cubic(BgrImage src, ReadOnlySpan<double> m, int width, int height)
    {
        double[] mi = CvGeometry.Invert3x3(m);
        float m0 = (float)mi[0], m1 = (float)mi[1], m2 = (float)mi[2], m3 = (float)mi[3], m4 = (float)mi[4];
        float m5 = (float)mi[5], m6 = (float)mi[6], m7 = (float)mi[7], m8 = (float)mi[8];
        int sw = src.Width, sh = src.Height, stride = sw * 3;
        byte[] s = Padded(src);
        int bigw = Math.Max(sw, 16), bigh = Math.Max(sh, 16);
        float minx = -bigw, maxx = bigw * 2, miny = -bigh, maxy = bigh * 2;
        const float A = -0.75f;
        var dst = new BgrImage(width, height);
        int* xo = stackalloc int[4];
        int* yo = stackalloc int[4];
        fixed (byte* sp = s, dp = dst.Pixels)
        {
            bool vec = Avx2.IsSupported && Fma.IsSupported;
            int* tmp = stackalloc int[24];
            for (int y = 0; y < height; y++)
            {
                float mx = ((float)y * m1) + m2;
                float my = ((float)y * m4) + m5;
                float mz = ((float)y * m7) + m8;
                int x = 0;
                if (vec)
                {
                    for (; x + 8 <= width; x += 8)
                    {
                        CubicVector8(sp, sw, sh, stride, x, mx, my, mz, m0, m3, m6, minx, maxx, miny, maxy, tmp);
                        byte* o = dp + (((y * width) + x) * 3);
                        for (int i = 0; i < 24; i++)
                        {
                            o[i] = (byte)tmp[i];
                        }
                    }
                }

                for (; x < width; x++)
                {
                    double xf = x;
                    double invz = 1.0 / (mz + (m6 * xf));
                    float xs = (float)((mx + (m0 * xf)) * invz);
                    float ys = (float)((my + (m3 * xf)) * invz);
                    float vx = Math.Min(Math.Max(xs, minx), maxx);
                    float vy = Math.Min(Math.Max(ys, miny), maxy);
                    int ix = (int)MathF.Floor(vx), iy = (int)MathF.Floor(vy);
                    (float wx0, float wx1, float wx2, float wx3) = Weights(vx - ix, A);
                    (float wy0, float wy1, float wy2, float wy3) = Weights(vy - iy, A);
                    ix--;
                    iy--;
                    if (ix >= 0 && ix + 3 < sw && iy >= 0 && iy + 3 < sh)
                    {
                        for (int k = 0; k < 4; k++)
                        {
                            xo[k] = (ix + k) * 3;
                            yo[k] = (iy + k) * stride;
                        }
                    }
                    else
                    {
                        for (int k = 0; k < 4; k++)
                        {
                            xo[k] = Math.Clamp(ix + k, 0, sw - 1) * 3;
                            yo[k] = Math.Clamp(iy + k, 0, sh - 1) * stride;
                        }
                    }

                    Vector128<float> vwx0 = Vector128.Create(wx0), vwx1 = Vector128.Create(wx1), vwx2 = Vector128.Create(wx2), vwx3 = Vector128.Create(wx3);
                    Vector128<float> acc = Vector128<float>.Zero;
                    acc = Vector128.FusedMultiplyAdd(Row(sp + yo[0], xo, vwx0, vwx1, vwx2, vwx3), Vector128.Create(wy0), acc);
                    acc = Vector128.FusedMultiplyAdd(Row(sp + yo[1], xo, vwx0, vwx1, vwx2, vwx3), Vector128.Create(wy1), acc);
                    acc = Vector128.FusedMultiplyAdd(Row(sp + yo[2], xo, vwx0, vwx1, vwx2, vwx3), Vector128.Create(wy2), acc);
                    acc = Vector128.FusedMultiplyAdd(Row(sp + yo[3], xo, vwx0, vwx1, vwx2, vwx3), Vector128.Create(wy3), acc);
                    Store3(acc, dp + (((y * width) + x) * 3));
                }
            }
        }

        return dst;
    }

    /// <summary>
    /// Eight outputs of <see cref="Cubic"/> at once (OpenCV's <c>bicubicVec</c>): every lane does the
    /// scalar arithmetic — the position in double, the weights and the per-row chains of fused
    /// multiply-adds in float — with the taps fetched by AVX2 gathers (four bytes at a pixel: B, G,
    /// R and one ignored) at clamped positions. Writes B, G, R of the eight pixels to
    /// <paramref name="o"/> as ints.
    /// </summary>
    private static unsafe void CubicVector8(byte* sp, int sw, int sh, int stride, int x, float mx, float my, float mz, float m0, float m3, float m6,
        float minx, float maxx, float miny, float maxy, int* o)
    {
        Vector256<double> xLo = Vector256.Create((double)x, x + 1, x + 2, x + 3), xHi = xLo + Vector256.Create(4.0);
        Vector256<float> vx = Vector256.Create(Coord(xLo, mx, mz, m0, m6), Coord(xHi, mx, mz, m0, m6));
        Vector256<float> vy = Vector256.Create(Coord(xLo, my, mz, m3, m6), Coord(xHi, my, mz, m3, m6));
        vx = Vector256.Min(Vector256.Max(vx, Vector256.Create(minx)), Vector256.Create(maxx));
        vy = Vector256.Min(Vector256.Max(vy, Vector256.Create(miny)), Vector256.Create(maxy));
        Vector256<float> fx = Avx.RoundToNegativeInfinity(vx), fy = Avx.RoundToNegativeInfinity(vy);
        Vector256<int> ix = Avx.ConvertToVector256Int32WithTruncation(fx) - Vector256<int>.One;
        Vector256<int> iy = Avx.ConvertToVector256Int32WithTruncation(fy) - Vector256<int>.One;
        (Vector256<float> wx0, Vector256<float> wx1, Vector256<float> wx2, Vector256<float> wx3) = Weights(vx - fx);
        (Vector256<float> wy0, Vector256<float> wy1, Vector256<float> wy2, Vector256<float> wy3) = Weights(vy - fy);
        Vector256<int> xmax = Vector256.Create(sw - 1), ymax = Vector256.Create(sh - 1);
        Vector256<int> x0 = Vector256.Min(Vector256.Max(ix, Vector256<int>.Zero), xmax) * 3;
        Vector256<int> x1 = Vector256.Min(Vector256.Max(ix + Vector256.Create(1), Vector256<int>.Zero), xmax) * 3;
        Vector256<int> x2 = Vector256.Min(Vector256.Max(ix + Vector256.Create(2), Vector256<int>.Zero), xmax) * 3;
        Vector256<int> x3 = Vector256.Min(Vector256.Max(ix + Vector256.Create(3), Vector256<int>.Zero), xmax) * 3;
        Vector256<float> b = default, g = default, r = default;
        for (int k = 0; k < 4; k++)
        {
            Vector256<int> row = Vector256.Min(Vector256.Max(iy + Vector256.Create(k), Vector256<int>.Zero), ymax) * stride;
            Vector256<int> t0 = Avx2.GatherVector256((int*)sp, row + x0, 1);
            Vector256<int> t1 = Avx2.GatherVector256((int*)sp, row + x1, 1);
            Vector256<int> t2 = Avx2.GatherVector256((int*)sp, row + x2, 1);
            Vector256<int> t3 = Avx2.GatherVector256((int*)sp, row + x3, 1);
            Vector256<float> wy = k switch { 0 => wy0, 1 => wy1, 2 => wy2, _ => wy3 };
            b = Fma.MultiplyAdd(RowSum(t0, t1, t2, t3, 0, wx0, wx1, wx2, wx3), wy, b);
            g = Fma.MultiplyAdd(RowSum(t0, t1, t2, t3, 8, wx0, wx1, wx2, wx3), wy, g);
            r = Fma.MultiplyAdd(RowSum(t0, t1, t2, t3, 16, wx0, wx1, wx2, wx3), wy, r);
        }

        Vector256<int> lo = Vector256<int>.Zero, hi = Vector256.Create(255);
        Vector256<int> bi = Vector256.Min(Vector256.Max(Avx.ConvertToVector256Int32(b), lo), hi);
        Vector256<int> gi = Vector256.Min(Vector256.Max(Avx.ConvertToVector256Int32(g), lo), hi);
        Vector256<int> ri = Vector256.Min(Vector256.Max(Avx.ConvertToVector256Int32(r), lo), hi);
        for (int i = 0; i < 8; i++)
        {
            o[i * 3] = bi.GetElement(i);
            o[(i * 3) + 1] = gi.GetElement(i);
            o[(i * 3) + 2] = ri.GetElement(i);
        }
    }

    /// <summary><c>float((m + mk·x) · (1 / (mz + m6·x)))</c> for four x, in double.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Coord(Vector256<double> x, float m, float mz, float mk, float m6)
    {
        Vector256<double> invz = Vector256<double>.One / (Vector256.Create((double)mz) + (Vector256.Create((double)m6) * x));
        return Avx.ConvertToVector128Single((Vector256.Create((double)m) + (Vector256.Create((double)mk) * x)) * invz);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> RowSum(Vector256<int> t0, Vector256<int> t1, Vector256<int> t2, Vector256<int> t3, int shift,
        Vector256<float> w0, Vector256<float> w1, Vector256<float> w2, Vector256<float> w3)
    {
        Vector256<int> m = Vector256.Create(0xFF);
        Vector256<float> v0 = Avx.ConvertToVector256Single((t0 >>> shift) & m), v1 = Avx.ConvertToVector256Single((t1 >>> shift) & m);
        Vector256<float> v2 = Avx.ConvertToVector256Single((t2 >>> shift) & m), v3 = Avx.ConvertToVector256Single((t3 >>> shift) & m);
        Vector256<float> sum = Fma.MultiplyAdd(v1, w1, v0 * w0);
        sum = Fma.MultiplyAdd(v2, w2, sum);
        return Fma.MultiplyAdd(v3, w3, sum);
    }

    /// <summary>The weights of <see cref="Weights(float, float)"/> for eight fractions (A = −0.75).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (Vector256<float>, Vector256<float>, Vector256<float>, Vector256<float>) Weights(Vector256<float> alpha)
    {
        const float A = -0.75f;
        Vector256<float> a = Vector256.Create(A);
        Vector256<float> a2 = alpha * alpha;
        Vector256<float> b = Vector256<float>.One - alpha;
        Vector256<float> b2 = b * b;
        Vector256<float> w0 = a * (alpha * b2);
        Vector256<float> w3 = a * (a2 * b);
        Vector256<float> w1 = Fma.MultiplyAdd(a2, Fma.MultiplyAdd(Vector256.Create(A + 2f), alpha, Vector256.Create(-(A + 3f))), Vector256<float>.One);
        return (w0, w1, Vector256<float>.One - w0 - w1 - w3, w3);
    }

    /// <summary>One source row's four taps: <c>fma(v3, w3, fma(v2, w2, fma(v1, w1, v0·w0)))</c> per channel lane.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector128<float> Row(byte* row, int* xo, Vector128<float> w0, Vector128<float> w1, Vector128<float> w2, Vector128<float> w3)
    {
        Vector128<float> sum = Vector128.FusedMultiplyAdd(Load(row + xo[1]), w1, Load(row + xo[0]) * w0);
        sum = Vector128.FusedMultiplyAdd(Load(row + xo[2]), w2, sum);
        return Vector128.FusedMultiplyAdd(Load(row + xo[3]), w3, sum);
    }

    /// <summary>The vector <c>bicubicWeights</c> (Keys, parameter <paramref name="a"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static (float, float, float, float) Weights(float alpha, float a)
    {
        float a2 = alpha * alpha;
        float b = 1f - alpha;
        float b2 = b * b;
        float w0 = a * (alpha * b2);
        float w3 = a * (a2 * b);
        float w1 = MathF.FusedMultiplyAdd(a2, MathF.FusedMultiplyAdd(a + 2f, alpha, -(a + 3f)), 1f);
        return (w0, w1, 1f - w0 - w1 - w3, w3);
    }
}
