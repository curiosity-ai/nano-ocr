using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NanoOcr.Core;

namespace NanoOcr.Quantized;

/// <summary>
/// The requantization ONNX Runtime's <c>QLinearConv</c> applies to a finished int32 sum (MLAS's
/// <c>MlasRequantizeOutput</c>): <c>q = clamp(rint(float(acc + bias) · scale) + zp, 0, 255)</c>
/// with <c>scale = (sx · sw[c]) / sy</c> in float and round-half-even. Checked against ONNX
/// Runtime 1.29 on random sums of every convolution shape the SumoOCR models have.
/// </summary>
internal static class Requant
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte One(float accPlusBias, float scale, int zp)
    {
        int v = (int)MathF.Round(accPlusBias * scale, MidpointRounding.ToEven) + zp;
        return (byte)Math.Clamp(v, 0, 255);
    }

    /// <summary><see cref="Quantize(float, float, int)"/> of a span, eight values at a time (the same division and rounding).</summary>
    public static unsafe void Quantize(ReadOnlySpan<float> src, Span<byte> dst, float scale, int zp)
    {
        int i = 0, n = src.Length;
        if (Avx2.IsSupported)
        {
            Vector256<float> vs = Vector256.Create(scale), vz = Vector256.Create((float)zp);
            Vector256<float> lo = Vector256<float>.Zero, hi = Vector256.Create(255f);
            fixed (float* s = src)
            fixed (byte* d = dst)
            {
                for (; i <= n - 8; i += 8)
                {
                    Vector256<float> v = Avx.RoundToNearestInteger(Avx.Divide(Avx.LoadVector256(s + i), vs)) + vz;
                    Vector256<int> q = Avx.ConvertToVector256Int32(Vector256.Min(Vector256.Max(v, lo), hi));
                    Vector128<short> w = Sse2.PackSignedSaturate(q.GetLower(), q.GetUpper());
                    Unsafe.WriteUnaligned(d + i, Sse2.PackUnsignedSaturate(w, w).AsUInt64().ToScalar());
                }
            }
        }

        for (; i < n; i++)
        {
            dst[i] = Quantize(src[i], scale, zp);
        }
    }

    /// <summary>ONNX Runtime's <c>QuantizeLinear</c>: <c>clamp(rint(x / scale) + zp)</c> — a division, not a reciprocal.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static byte Quantize(float x, float scale, int zp)
    {
        float v = MathF.Round(x / scale, MidpointRounding.ToEven) + zp;
        return (byte)Math.Clamp(v, 0f, 255f);
    }

    /// <summary>Eight finished sums (bias included, as floats) → eight bytes, vectorized when AVX-512 is there.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void Store8(Vector256<float> accPlusBias, Vector256<float> scale, Vector256<int> zp, byte* dst)
    {
        Vector256<int> q = Avx.ConvertToVector256Int32(Avx.Multiply(accPlusBias, scale)) + zp;
        q = Vector256.Min(Vector256.Max(q, Vector256<int>.Zero), Vector256.Create(255));
        if (Avx512F.VL.IsSupported)
        {
            Unsafe.WriteUnaligned(dst, Avx512F.VL.ConvertToVector128Byte(q).AsUInt64().ToScalar());
        }
        else
        {
            for (int i = 0; i < 8; i++)
            {
                dst[i] = (byte)q.GetElement(i);
            }
        }
    }

    /// <summary>Sixteen float sums (bias included) → sixteen bytes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void Store16(Vector512<float> accPlusBias, Vector512<float> scale, Vector512<int> zp, byte* dst)
    {
        Vector512<int> q = Avx512F.ConvertToVector512Int32(Avx512F.Multiply(accPlusBias, scale)) + zp;
        q = Vector512.Min(Vector512.Max(q, Vector512<int>.Zero), Vector512.Create(255));
        Avx512F.ConvertToVector128Byte(q).Store(dst);
    }
}

/// <summary>
/// A convolution's weights packed for the u8×s8 kernels, and everything its requantization needs.
/// <para>
/// Sums are over raw input bytes: <c>Σ x·w</c>, then <c>bias' = bias − zx·Σw</c> restores
/// <c>Σ (x − zx)·w + bias</c> exactly (integers), so padding is filled with the input zero point —
/// which is what dequantize-then-pad-with-zero means in the quantized domain.
/// </para>
/// </summary>
internal sealed class PackedQConv
{
    /// <summary>Output channels, and output channels rounded up to 16.</summary>
    public int Cout, CoutPadded;

    /// <summary>Reduction length (Cin·kh·kw, or kh·kw for depthwise) and that rounded up to 4.</summary>
    public int K, KPadded;

    /// <summary>[CoutPadded/16][KPadded/4][16][4] bytes for the VNNI kernel.</summary>
    public sbyte[] Vnni = [];

    /// <summary>Plain weights as floats, [K][Cout] (depthwise: [taps][C]).</summary>
    public float[] WeightsT = [];

    /// <summary>bias − zx·Σw per output channel (CoutPadded long).</summary>
    public int[] Bias = [];

    /// <summary>The same as floats (exact for the magnitudes involved).</summary>
    public float[] BiasF = [];

    /// <summary>(sx · sw[c]) / sy per output channel (CoutPadded long).</summary>
    public float[] Scale = [];

    /// <summary>Output zero point.</summary>
    public int OutZero;
}

/// <summary>
/// The integer kernels: u8 activations (NHWC) × s8 weights → int32 → u8, as ONNX Runtime's
/// <c>QLinearConv</c> computes them. Integer sums are exact, so these match ONNX Runtime bit for bit
/// on machines where its kernel does not saturate (VNNI hardware; see the README).
/// </summary>
internal static unsafe class Int8Kernels
{
    /// <summary>Whether the 512-bit kernels are used where available (false: the 256-bit ones, for A/B runs).</summary>
    public static bool Gemm512Enabled { get; set; } = true;

    /// <summary>Whether the 256-bit VNNI dot products (vpdpbusd) are available.</summary>
    public static bool Vnni => AvxVnni.IsSupported && Avx512F.VL.IsSupported;

    /// <summary>
    /// <c>out[p, c] = requant(Σ_k a[p, k] · w[c, k] + bias'[c])</c> for <paramref name="rows"/> rows of
    /// <paramref name="a"/> (each <paramref name="lda"/> bytes apart, the first <c>KPadded</c> of
    /// which are read), written to <paramref name="dst"/> rows <paramref name="ldc"/> bytes apart.
    /// </summary>
    public static void Gemm(PackedQConv w, byte* a, int lda, int rows, byte* dst, int ldc, int cOffset = 0)
    {
        if (Vnni512 && Gemm512Enabled)
        {
            Gemm512(w, a, lda, rows, dst + cOffset, ldc);
            return;
        }

        if (Vnni)
        {
            int r = 0;
            for (; r + 6 <= rows; r += 6)
            {
                for (int cb = 0; cb < w.CoutPadded; cb += 16)
                {
                    Kernel6(w, cb, a + (long)r * lda, lda, dst + (long)r * ldc + cOffset, ldc);
                }
            }

            for (; r < rows; r++)
            {
                for (int cb = 0; cb < w.CoutPadded; cb += 16)
                {
                    Kernel1(w, cb, a + (long)r * lda, dst + (long)r * ldc + cOffset);
                }
            }

            return;
        }

        // Exact scalar path for machines without VNNI.
        fixed (float* wt = w.WeightsT)
        {
            for (int r = 0; r < rows; r++)
            {
                byte* row = a + (long)r * lda;
                for (int c = 0; c < w.Cout; c++)
                {
                    int acc = 0;
                    for (int k = 0; k < w.K; k++)
                    {
                        acc += row[k] * (int)wt[k * w.Cout + c];
                    }

                    dst[(long)r * ldc + cOffset + c] = Requant.One(acc + w.Bias[c], w.Scale[c], w.OutZero);
                }
            }
        }
    }

    /// <summary>Whether the 512-bit VNNI dot products are available (one 16-channel block a vector).</summary>
    public static bool Vnni512 => AvxVnni.V512.IsSupported && Avx512F.IsSupported;

    /// <summary>
    /// <see cref="Gemm"/> on 512-bit VNNI: eight rows × 32 channels a tile (sixteen accumulators),
    /// eight rows × 16 for an odd block, one row × 16 for the last rows. Integer sums are exact, so
    /// the bytes equal the 256-bit kernels'.
    /// </summary>
    private static void Gemm512(PackedQConv w, byte* a, int lda, int rows, byte* dst, int ldc)
    {
        int r = 0;
        for (; r + 8 <= rows; r += 8)
        {
            int cb = 0;
            for (; cb + 32 <= w.CoutPadded; cb += 32)
            {
                Kernel8x32(w, cb, a + (long)r * lda, lda, dst + (long)r * ldc, ldc);
            }

            if (cb < w.CoutPadded)
            {
                Kernel8x16(w, cb, a + (long)r * lda, lda, dst + (long)r * ldc, ldc);
            }
        }

        for (; r < rows; r++)
        {
            for (int cb = 0; cb < w.CoutPadded; cb += 16)
            {
                Kernel1x16(w, cb, a + (long)r * lda, dst + (long)r * ldc);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel8x32(PackedQConv w, int cb, byte* a, int lda, byte* dst, int ldc)
    {
        Vector512<int> c00 = default, c01 = default, c10 = default, c11 = default, c20 = default, c21 = default, c30 = default, c31 = default, c40 = default, c41 = default, c50 = default, c51 = default, c60 = default, c61 = default, c70 = default, c71 = default;
        int k4 = w.KPadded >> 2;
        fixed (sbyte* pw0 = w.Vnni)
        {
            sbyte* p0 = pw0 + (long)cb * w.KPadded, p1 = p0 + 16L * w.KPadded;
            byte* a0 = a, a1 = a + 1 * lda, a2 = a + 2 * lda, a3 = a + 3 * lda, a4 = a + 4 * lda, a5 = a + 5 * lda, a6 = a + 6 * lda, a7 = a + 7 * lda;
            for (int k = 0; k < k4; k++)
            {
                int o = k << 2;
                Vector512<sbyte> w0 = Vector512.Load(p0 + (o << 4)), w1 = Vector512.Load(p1 + (o << 4));
                Vector512<byte> x;
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte();
                c00 = AvxVnni.V512.MultiplyWideningAndAdd(c00, x, w0);
                c01 = AvxVnni.V512.MultiplyWideningAndAdd(c01, x, w1);
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte();
                c10 = AvxVnni.V512.MultiplyWideningAndAdd(c10, x, w0);
                c11 = AvxVnni.V512.MultiplyWideningAndAdd(c11, x, w1);
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a2 + o)).AsByte();
                c20 = AvxVnni.V512.MultiplyWideningAndAdd(c20, x, w0);
                c21 = AvxVnni.V512.MultiplyWideningAndAdd(c21, x, w1);
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a3 + o)).AsByte();
                c30 = AvxVnni.V512.MultiplyWideningAndAdd(c30, x, w0);
                c31 = AvxVnni.V512.MultiplyWideningAndAdd(c31, x, w1);
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a4 + o)).AsByte();
                c40 = AvxVnni.V512.MultiplyWideningAndAdd(c40, x, w0);
                c41 = AvxVnni.V512.MultiplyWideningAndAdd(c41, x, w1);
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a5 + o)).AsByte();
                c50 = AvxVnni.V512.MultiplyWideningAndAdd(c50, x, w0);
                c51 = AvxVnni.V512.MultiplyWideningAndAdd(c51, x, w1);
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a6 + o)).AsByte();
                c60 = AvxVnni.V512.MultiplyWideningAndAdd(c60, x, w0);
                c61 = AvxVnni.V512.MultiplyWideningAndAdd(c61, x, w1);
                x = Vector512.Create(Unsafe.ReadUnaligned<int>(a7 + o)).AsByte();
                c70 = AvxVnni.V512.MultiplyWideningAndAdd(c70, x, w0);
                c71 = AvxVnni.V512.MultiplyWideningAndAdd(c71, x, w1);
            }
        }

        Epilogue16(w, cb, c00, dst + 0 * ldc);
        Epilogue16(w, cb + 16, c01, dst + 0 * ldc);
        Epilogue16(w, cb, c10, dst + 1 * ldc);
        Epilogue16(w, cb + 16, c11, dst + 1 * ldc);
        Epilogue16(w, cb, c20, dst + 2 * ldc);
        Epilogue16(w, cb + 16, c21, dst + 2 * ldc);
        Epilogue16(w, cb, c30, dst + 3 * ldc);
        Epilogue16(w, cb + 16, c31, dst + 3 * ldc);
        Epilogue16(w, cb, c40, dst + 4 * ldc);
        Epilogue16(w, cb + 16, c41, dst + 4 * ldc);
        Epilogue16(w, cb, c50, dst + 5 * ldc);
        Epilogue16(w, cb + 16, c51, dst + 5 * ldc);
        Epilogue16(w, cb, c60, dst + 6 * ldc);
        Epilogue16(w, cb + 16, c61, dst + 6 * ldc);
        Epilogue16(w, cb, c70, dst + 7 * ldc);
        Epilogue16(w, cb + 16, c71, dst + 7 * ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel8x16(PackedQConv w, int cb, byte* a, int lda, byte* dst, int ldc)
    {
        Vector512<int> c0 = default, c1 = default, c2 = default, c3 = default, c4 = default, c5 = default, c6 = default, c7 = default;
        int k4 = w.KPadded >> 2;
        fixed (sbyte* pw0 = w.Vnni)
        {
            sbyte* p0 = pw0 + (long)cb * w.KPadded;
            byte* a0 = a, a1 = a + 1 * lda, a2 = a + 2 * lda, a3 = a + 3 * lda, a4 = a + 4 * lda, a5 = a + 5 * lda, a6 = a + 6 * lda, a7 = a + 7 * lda;
            for (int k = 0; k < k4; k++)
            {
                int o = k << 2;
                Vector512<sbyte> w0 = Vector512.Load(p0 + (o << 4));
                c0 = AvxVnni.V512.MultiplyWideningAndAdd(c0, Vector512.Create(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte(), w0);
                c1 = AvxVnni.V512.MultiplyWideningAndAdd(c1, Vector512.Create(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte(), w0);
                c2 = AvxVnni.V512.MultiplyWideningAndAdd(c2, Vector512.Create(Unsafe.ReadUnaligned<int>(a2 + o)).AsByte(), w0);
                c3 = AvxVnni.V512.MultiplyWideningAndAdd(c3, Vector512.Create(Unsafe.ReadUnaligned<int>(a3 + o)).AsByte(), w0);
                c4 = AvxVnni.V512.MultiplyWideningAndAdd(c4, Vector512.Create(Unsafe.ReadUnaligned<int>(a4 + o)).AsByte(), w0);
                c5 = AvxVnni.V512.MultiplyWideningAndAdd(c5, Vector512.Create(Unsafe.ReadUnaligned<int>(a5 + o)).AsByte(), w0);
                c6 = AvxVnni.V512.MultiplyWideningAndAdd(c6, Vector512.Create(Unsafe.ReadUnaligned<int>(a6 + o)).AsByte(), w0);
                c7 = AvxVnni.V512.MultiplyWideningAndAdd(c7, Vector512.Create(Unsafe.ReadUnaligned<int>(a7 + o)).AsByte(), w0);
            }
        }

        Epilogue16(w, cb, c0, dst + 0 * ldc);
        Epilogue16(w, cb, c1, dst + 1 * ldc);
        Epilogue16(w, cb, c2, dst + 2 * ldc);
        Epilogue16(w, cb, c3, dst + 3 * ldc);
        Epilogue16(w, cb, c4, dst + 4 * ldc);
        Epilogue16(w, cb, c5, dst + 5 * ldc);
        Epilogue16(w, cb, c6, dst + 6 * ldc);
        Epilogue16(w, cb, c7, dst + 7 * ldc);
    }

    private static void Kernel1x16(PackedQConv w, int cb, byte* a, byte* dst)
    {
        Vector512<int> c0 = default;
        int k4 = w.KPadded >> 2;
        fixed (sbyte* pw0 = w.Vnni)
        {
            sbyte* p0 = pw0 + (long)cb * w.KPadded;
            for (int k = 0; k < k4; k++)
            {
                c0 = AvxVnni.V512.MultiplyWideningAndAdd(c0, Vector512.Create(Unsafe.ReadUnaligned<int>(a + (k << 2))).AsByte(), Vector512.Load(p0 + (k << 6)));
            }
        }

        Epilogue16(w, cb, c0, dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Epilogue16(PackedQConv w, int cb, Vector512<int> acc, byte* dst)
    {
        fixed (int* bias = w.Bias)
        fixed (float* scale = w.Scale)
        {
            Vector512<float> v = Vector512.ConvertToSingle(acc + Vector512.Load(bias + cb));
            int valid = w.Cout - cb;
            if (valid >= 16)
            {
                Requant.Store16(v, Vector512.Load(scale + cb), Vector512.Create(w.OutZero), dst + cb);
                return;
            }

            byte* tmp = stackalloc byte[16];
            Requant.Store16(v, Vector512.Load(scale + cb), Vector512.Create(w.OutZero), tmp);
            for (int i = 0; i < valid; i++)
            {
                dst[cb + i] = tmp[i];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel6(PackedQConv w, int cb, byte* a, int lda, byte* dst, int ldc)
    {
        Vector256<int> c00 = default, c01 = default, c10 = default, c11 = default, c20 = default, c21 = default;
        Vector256<int> c30 = default, c31 = default, c40 = default, c41 = default, c50 = default, c51 = default;
        int k4 = w.KPadded >> 2;
        fixed (sbyte* pw0 = w.Vnni)
        {
            sbyte* pw = pw0 + (long)cb * w.KPadded;
            byte* a0 = a, a1 = a + lda, a2 = a + 2 * lda, a3 = a + 3 * lda, a4 = a + 4 * lda, a5 = a + 5 * lda;
            for (int k = 0; k < k4; k++)
            {
                Vector256<sbyte> w0 = Vector256.Load(pw), w1 = Vector256.Load(pw + 32);
                pw += 64;
                int o = k << 2;
                Vector256<byte> x = Vector256.Create(Unsafe.ReadUnaligned<int>(a0 + o)).AsByte();
                c00 = AvxVnni.MultiplyWideningAndAdd(c00, x, w0);
                c01 = AvxVnni.MultiplyWideningAndAdd(c01, x, w1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a1 + o)).AsByte();
                c10 = AvxVnni.MultiplyWideningAndAdd(c10, x, w0);
                c11 = AvxVnni.MultiplyWideningAndAdd(c11, x, w1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a2 + o)).AsByte();
                c20 = AvxVnni.MultiplyWideningAndAdd(c20, x, w0);
                c21 = AvxVnni.MultiplyWideningAndAdd(c21, x, w1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a3 + o)).AsByte();
                c30 = AvxVnni.MultiplyWideningAndAdd(c30, x, w0);
                c31 = AvxVnni.MultiplyWideningAndAdd(c31, x, w1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a4 + o)).AsByte();
                c40 = AvxVnni.MultiplyWideningAndAdd(c40, x, w0);
                c41 = AvxVnni.MultiplyWideningAndAdd(c41, x, w1);
                x = Vector256.Create(Unsafe.ReadUnaligned<int>(a5 + o)).AsByte();
                c50 = AvxVnni.MultiplyWideningAndAdd(c50, x, w0);
                c51 = AvxVnni.MultiplyWideningAndAdd(c51, x, w1);
            }
        }

        Epilogue(w, cb, c00, c01, dst);
        Epilogue(w, cb, c10, c11, dst + ldc);
        Epilogue(w, cb, c20, c21, dst + 2 * ldc);
        Epilogue(w, cb, c30, c31, dst + 3 * ldc);
        Epilogue(w, cb, c40, c41, dst + 4 * ldc);
        Epilogue(w, cb, c50, c51, dst + 5 * ldc);
    }

    private static void Kernel1(PackedQConv w, int cb, byte* a, byte* dst)
    {
        Vector256<int> c0 = default, c1 = default;
        int k4 = w.KPadded >> 2;
        fixed (sbyte* pw0 = w.Vnni)
        {
            sbyte* pw = pw0 + (long)cb * w.KPadded;
            for (int k = 0; k < k4; k++)
            {
                Vector256<byte> x = Vector256.Create(Unsafe.ReadUnaligned<int>(a + (k << 2))).AsByte();
                c0 = AvxVnni.MultiplyWideningAndAdd(c0, x, Vector256.Load(pw));
                c1 = AvxVnni.MultiplyWideningAndAdd(c1, x, Vector256.Load(pw + 32));
                pw += 64;
            }
        }

        Epilogue(w, cb, c0, c1, dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Epilogue(PackedQConv w, int cb, Vector256<int> lo, Vector256<int> hi, byte* dst)
    {
        fixed (int* bias = w.Bias)
        fixed (float* scale = w.Scale)
        {
            Vector256<int> zp = Vector256.Create(w.OutZero);
            int valid = w.Cout - cb;
            if (valid >= 16)
            {
                Requant.Store8(Vector256.ConvertToSingle(lo + Vector256.Load(bias + cb)), Vector256.Load(scale + cb), zp, dst + cb);
                Requant.Store8(Vector256.ConvertToSingle(hi + Vector256.Load(bias + cb + 8)), Vector256.Load(scale + cb + 8), zp, dst + cb + 8);
                return;
            }

            byte* tmp = stackalloc byte[16];
            Requant.Store8(Vector256.ConvertToSingle(lo + Vector256.Load(bias + cb)), Vector256.Load(scale + cb), zp, tmp);
            Requant.Store8(Vector256.ConvertToSingle(hi + Vector256.Load(bias + cb + 8)), Vector256.Load(scale + cb + 8), zp, tmp + 8);
            for (int i = 0; i < valid; i++)
            {
                dst[cb + i] = tmp[i];
            }
        }
    }

    /// <summary>
    /// Packs a convolution: <paramref name="weights"/> is [Cout][K] int8 (K = Cin/group · kh · kw in
    /// ONNX order (c, ky, kx)); for the VNNI kernel K is reordered to the NHWC im2col order
    /// (ky, kx, c). <paramref name="depthwise"/> keeps [taps][C] floats only.
    /// </summary>
    public static PackedQConv Pack(long[] weights, int cout, int cin, int kh, int kw, bool depthwise,
        long[]? bias, float sx, int zx, float[] sw, float sy, int zy)
    {
        int taps = kh * kw;
        int k = depthwise ? taps : cin * taps;
        var p = new PackedQConv
        {
            Cout = cout,
            CoutPadded = (cout + 15) & ~15,
            K = k,
            KPadded = (k + 3) & ~3,
            OutZero = zy,
        };
        p.Bias = new int[p.CoutPadded];
        p.BiasF = new float[p.CoutPadded];
        p.Scale = new float[p.CoutPadded];
        p.WeightsT = new float[k * cout];
        if (!depthwise)
        {
            p.Vnni = new sbyte[p.CoutPadded * p.KPadded];
        }

        for (int c = 0; c < cout; c++)
        {
            long sum = 0;
            for (int t = 0; t < taps; t++)
            {
                for (int ci = 0; ci < (depthwise ? 1 : cin); ci++)
                {
                    long v = weights[(long)c * (depthwise ? taps : cin * taps) + ci * taps + t];
                    sum += v;
                    int kk = depthwise ? t : t * cin + ci; // NHWC im2col order
                    p.WeightsT[kk * cout + c] = v;
                    if (!depthwise)
                    {
                        int cb = c >> 4, lane = c & 15;
                        p.Vnni[(long)cb * 16 * p.KPadded + (kk >> 2) * 64 + lane * 4 + (kk & 3)] = (sbyte)v;
                    }
                }
            }

            long b = (bias is null ? 0 : bias[c]) - (long)zx * sum;
            p.Bias[c] = checked((int)b);
            p.BiasF[c] = b;
            p.Scale[c] = sx * sw[c] / sy;
        }

        return p;
    }
}
