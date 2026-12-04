using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using NanoOcr.Core;

namespace NanoOcr.Quantized;

/// <summary>One compiled operation of a <see cref="QdqSession"/>: reads slots, writes one.</summary>
internal abstract class Step
{
    /// <summary>Input slots.</summary>
    public int[] Inputs = [];

    /// <summary>Output slot.</summary>
    public int Output;

    /// <summary>The ONNX tensor the output is (for observers and error messages).</summary>
    public string Name = "";

    /// <summary>A short label for profiles.</summary>
    public abstract string Kind { get; }

    public abstract QValue Run(QValue[] x);

    /// <summary>Output size of a convolution or pool along one axis.</summary>
    internal static (int Out, int PadBegin) Geometry(int size, int k, int stride, int padBegin, int padEnd, bool sameUpper)
    {
        if (sameUpper)
        {
            int o = (size + stride - 1) / stride;
            int total = Math.Max((o - 1) * stride + k - size, 0);
            return (o, total / 2);
        }

        return ((size + padBegin + padEnd - k) / stride + 1, padBegin);
    }
}

/// <summary>Kernel geometry of a 2-D (or 1-D, as 1×k) convolution or pool.</summary>
internal readonly record struct ConvGeometry(int Kh, int Kw, int Sh, int Sw, int PadTop, int PadLeft, int PadBottom, int PadRight, bool SameUpper)
{
    public (int Oh, int Ow, int Pt, int Pl) Output(int h, int w)
    {
        (int oh, int pt) = Step.Geometry(h, Kh, Sh, PadTop, PadBottom, SameUpper);
        (int ow, int pl) = Step.Geometry(w, Kw, Sw, PadLeft, PadRight, SameUpper);
        return (oh, ow, pt, pl);
    }
}

// ───────────────────────────────── integer steps ─────────────────────────────────

/// <summary><c>QuantizeLinear</c> of a float tensor (NCHW input or channels-last) → channels-last bytes.</summary>
internal sealed class QuantizeStep(float scale, int zero) : Step
{
    public override string Kind => "Quantize";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        bool cl = a.Shape.Length is 3 or 4;
        QValue o = QValue.Bytes(a.Shape, cl, scale, zero);
        float[] f = a.F!;
        byte[] u = o.U8!;
        if (cl && !a.ChannelsLast)
        {
            int c = a.C, hw = a.Pixels;
            for (int n = 0; n < a.N; n++)
            {
                for (int ch = 0; ch < c; ch++)
                {
                    int src = (n * c + ch) * hw, dst = n * hw * c + ch;
                    for (int p = 0; p < hw; p++)
                    {
                        u[dst + p * c] = Requant.Quantize(f[src + p], scale, zero);
                    }
                }
            }
        }
        else
        {
            Parallelism.For(a.Length, a.Length, (s, e) => Requant.Quantize(f.AsSpan(s, e - s), u.AsSpan(s, e - s), scale, zero));
        }

        return o;
    }
}

/// <summary>A byte → byte table (a <c>DequantizeLinear → unary ops → QuantizeLinear</c> chain).</summary>
internal sealed class LutStep(byte[] table, float scale, int zero) : Step
{
    public byte[] Table => table;

    public float Scale => scale;

    public int Zero => zero;

    public override string Kind => "Lut";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        QValue o = QValue.Bytes(a.Shape, a.ChannelsLast, scale, zero);
        Apply(table, a.U8!, o.U8!, a.Length);
        return o;
    }

    public static void Apply(byte[] table, byte[] src, byte[] dst, int n)
    {
        Parallelism.For(n, n / 4, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                dst[i] = table[src[i]];
            }
        });
    }
}

/// <summary>A byte → float table: a <c>DequantizeLinear</c> (and unary ops after it) materialized.</summary>
internal sealed class LutFloatStep(float[] table) : Step
{
    public override string Kind => "Dequantize";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        QValue o = QValue.Floats(a.Shape, a.ChannelsLast);
        byte[] s = a.U8!;
        float[] d = o.F!;
        Parallelism.For(a.Length, a.Length / 4, (b, e) => Gather(table, s.AsSpan(b, e - b), d.AsSpan(b, e - b)));
        return o;
    }

    /// <summary><c>dst[i] = table[src[i]]</c>, eight at a time with AVX2 gathers.</summary>
    internal static unsafe void Gather(float[] table, ReadOnlySpan<byte> src, Span<float> dst)
    {
        int i = 0, n = src.Length;
        fixed (float* t = table)
        fixed (byte* sp = src)
        fixed (float* dp = dst)
        {
            if (Avx2.IsSupported)
            {
                for (; i <= n - 8; i += 8)
                {
                    Vector256<int> idx = Avx2.ConvertToVector256Int32(sp + i);
                    Avx.Store(dp + i, Avx2.GatherVector256(t, idx, 4));
                }
            }

            for (; i < n; i++)
            {
                dp[i] = t[sp[i]];
            }
        }
    }
}

/// <summary>
/// <c>QLinearConv</c> on channels-last bytes: 1×1 convolutions straight from the input rows,
/// others through an im2col whose padding is the input zero point, both on the VNNI GEMM;
/// depthwise convolutions in float lanes (their integer sums stay below 2²⁴, so float FMAs are
/// exact and the requantization sees the same integer). An optional table after the
/// requantization is the following <c>DequantizeLinear → unary → QuantizeLinear</c> fused in.
/// </summary>
internal sealed class QConvStep(PackedQConv w, ConvGeometry g, bool depthwise, float outScale, byte[]? lut, float lutScale, int lutZero) : Step
{
    public PackedQConv Weights => w;

    /// <summary>The byte table folded into the requantization, if any.</summary>
    public byte[]? FusedTable => lut;

    /// <summary>This convolution with <paramref name="l"/>'s table folded in, writing <paramref name="l"/>'s output.</summary>
    public QConvStep WithTable(LutStep l) =>
        new(w, g, depthwise, outScale, l.Table, l.Scale, l.Zero) { Inputs = Inputs, Output = l.Output, Name = l.Name };

    public override string Kind => depthwise ? "QConvDw" : g.Kh * g.Kw == 1 ? "QConv1x1" : "QConv";

    public override unsafe QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int n = a.N, h = a.H, wd = a.W, c = a.C;
        (int oh, int ow, int pt, int pl) = g.Output(h, wd);
        int[] shape = a.Shape.Length == 3 ? [n, w.Cout, ow] : [n, w.Cout, oh, ow];
        QValue o = lut is null ? QValue.Bytes(shape, true, outScale, w.OutZero) : QValue.Bytes(shape, true, lutScale, lutZero);
        if (depthwise)
        {
            Depthwise(a, o, oh, ow, pt, pl);
        }
        else if (g.Kh == 1 && g.Kw == 1 && g.Sh == 1 && g.Sw == 1 && pt == 0 && pl == 0 && (c & 3) == 0)
        {
            int rows = n * h * wd;
            fixed (byte* src = a.U8, dst = o.U8)
            {
                byte* s0 = src, d0 = dst;
                Parallelism.For((rows + 5) / 6, (long)rows * c * w.Cout, (b, e) =>
                {
                    int r0 = b * 6, r1 = Math.Min(rows, e * 6);
                    Int8Kernels.Gemm(w, s0 + (long)r0 * c, c, r1 - r0, d0 + (long)r0 * w.Cout, w.Cout);
                    ApplyLut(d0 + (long)r0 * w.Cout, (r1 - r0) * w.Cout);
                });
            }
        }
        else
        {
            General(a, o, oh, ow, pt, pl);
        }

        return o;
    }

    private unsafe void ApplyLut(byte* p, int count)
    {
        if (lut is null)
        {
            return;
        }

        fixed (byte* t = lut)
        {
            for (int i = 0; i < count; i++)
            {
                p[i] = t[p[i]];
            }
        }
    }

    private unsafe void General(QValue a, QValue o, int oh, int ow, int pt, int pl)
    {
        int n = a.N, h = a.H, wd = a.W, c = a.C;
        int kp = w.KPadded;
        byte zx = (byte)a.Zero;
        fixed (byte* src0 = a.U8, dst0 = o.U8)
        {
            byte* src = src0, dst = dst0;
            int rowsTotal = n * oh;
            Parallelism.For(rowsTotal, (long)rowsTotal * ow * w.K * w.Cout, (b, e) =>
            {
                byte[] colArr = ArrayPool<byte>.Shared.Rent(ow * kp + 64);
                fixed (byte* col = colArr)
                {
                    for (int r = b; r < e; r++)
                    {
                        int img = r / oh, oy = r - img * oh;
                        // im2col of one output row, (ky, kx, c) order, padded with the zero point.
                        int span = g.Kw * c;
                        for (int ox = 0; ox < ow; ox++)
                        {
                            byte* d = col + (long)ox * kp;
                            int t = 0;
                            int ix0 = ox * g.Sw - pl;
                            if (ix0 >= 0 && ix0 + g.Kw <= wd)
                            {
                                // Inside horizontally: each kernel row is kw·c contiguous bytes.
                                for (int ky = 0; ky < g.Kh; ky++, t += span)
                                {
                                    int iy = oy * g.Sh - pt + ky;
                                    if ((uint)iy < (uint)h)
                                    {
                                        Buffer.MemoryCopy(src + ((long)(img * h + iy) * wd + ix0) * c, d + t, span, span);
                                    }
                                    else
                                    {
                                        new Span<byte>(d + t, span).Fill(zx);
                                    }
                                }

                                for (; t < kp; t++)
                                {
                                    d[t] = 0;
                                }

                                continue;
                            }

                            for (int ky = 0; ky < g.Kh; ky++)
                            {
                                int iy = oy * g.Sh - pt + ky;
                                for (int kx = 0; kx < g.Kw; kx++, t += c)
                                {
                                    int ix = ox * g.Sw - pl + kx;
                                    if ((uint)iy < (uint)h && (uint)ix < (uint)wd)
                                    {
                                        Buffer.MemoryCopy(src + ((long)(img * h + iy) * wd + ix) * c, d + t, c, c);
                                    }
                                    else
                                    {
                                        new Span<byte>(d + t, c).Fill(zx);
                                    }
                                }
                            }

                            for (; t < kp; t++)
                            {
                                d[t] = 0;
                            }
                        }

                        byte* orow = dst + (long)r * ow * w.Cout;
                        Int8Kernels.Gemm(w, col, kp, ow, orow, w.Cout);
                        ApplyLut(orow, ow * w.Cout);
                    }
                }

                ArrayPool<byte>.Shared.Return(colArr);
            });
        }
    }

    /// <summary>
    /// Depthwise k×k: three input rows are widened to floats (padding = zero point) and each output
    /// row is an FMA chain per tap, 16 channels per vector — exact integers in float.
    /// </summary>
    private unsafe void Depthwise(QValue a, QValue o, int oh, int ow, int pt, int pl)
    {
        int n = a.N, h = a.H, wd = a.W, c = a.C;
        int kh = g.Kh, kw = g.Kw;
        int pw = (ow - 1) * g.Sw + kw; // padded row width needed
        float zx = a.Zero;
        float[] wt = w.WeightsT; // [taps][C]
        fixed (byte* src0 = a.U8, dst0 = o.U8)
        {
            byte* src = src0, dst = dst0;
            int rowsTotal = n * oh;
            Parallelism.For(rowsTotal, (long)rowsTotal * ow * c * kh * kw, (b, e) =>
            {
                float[] rowsArr = ArrayPool<float>.Shared.Rent(kh * pw * c + 16);
                float[] accArr = ArrayPool<float>.Shared.Rent(c + 16);
                fixed (float* rows = rowsArr, wp = wt, acc = accArr, bias = w.BiasF, scale = w.Scale)
                {
                    for (int r = b; r < e; r++)
                    {
                        int img = r / oh, oy = r - img * oh;
                        for (int ky = 0; ky < kh; ky++)
                        {
                            int iy = oy * g.Sh - pt + ky;
                            float* row = rows + (long)ky * pw * c;
                            for (int px = 0; px < pw; px++)
                            {
                                int ix = px - pl;
                                float* d = row + (long)px * c;
                                if ((uint)iy < (uint)h && (uint)ix < (uint)wd)
                                {
                                    Widen(src + ((long)(img * h + iy) * wd + ix) * c, d, c);
                                }
                                else
                                {
                                    new Span<float>(d, c).Fill(zx);
                                }
                            }
                        }

                        byte* orow = dst + (long)r * ow * c;
                        int ox4 = 0;
                        if (Vector512.IsHardwareAccelerated && Avx512F.IsSupported && c % 16 == 0)
                        {
                            // Four outputs at once: each weight loaded once, four independent chains,
                            // each in the same (ky, kx) order as the single-output loop below.
                            long st = (long)g.Sw * c;
                            Vector512<int> zpv = Vector512.Create(w.OutZero);
                            for (; ox4 + 4 <= ow; ox4 += 4)
                            {
                                for (int ch = 0; ch < c; ch += 16)
                                {
                                    Vector512<float> s0 = Vector512<float>.Zero, s1 = s0, s2 = s0, s3 = s0;
                                    for (int ky = 0; ky < kh; ky++)
                                    {
                                        float* row = rows + (long)ky * pw * c + (long)ox4 * st + ch;
                                        float* wrow = wp + ky * kw * c + ch;
                                        for (int kx = 0; kx < kw; kx++)
                                        {
                                            Vector512<float> wv = Vector512.Load(wrow + kx * c);
                                            float* q = row + kx * c;
                                            s0 = Vector512.FusedMultiplyAdd(Vector512.Load(q), wv, s0);
                                            s1 = Vector512.FusedMultiplyAdd(Vector512.Load(q + st), wv, s1);
                                            s2 = Vector512.FusedMultiplyAdd(Vector512.Load(q + 2 * st), wv, s2);
                                            s3 = Vector512.FusedMultiplyAdd(Vector512.Load(q + 3 * st), wv, s3);
                                        }
                                    }

                                    Vector512<float> bv = Vector512.Load(bias + ch), sv = Vector512.Load(scale + ch);
                                    byte* od = orow + (long)ox4 * c + ch;
                                    Requant.Store16(s0 + bv, sv, zpv, od);
                                    Requant.Store16(s1 + bv, sv, zpv, od + c);
                                    Requant.Store16(s2 + bv, sv, zpv, od + 2 * c);
                                    Requant.Store16(s3 + bv, sv, zpv, od + 3 * c);
                                }
                            }
                        }

                        for (int ox = ox4; ox < ow; ox++)
                        {
                            int ch = 0;
                            if (Vector512.IsHardwareAccelerated && Avx512F.IsSupported)
                            {
                                for (; ch + 16 <= c; ch += 16)
                                {
                                    Vector512<float> s = Vector512<float>.Zero;
                                    for (int ky = 0; ky < kh; ky++)
                                    {
                                        float* row = rows + (long)ky * pw * c + (long)ox * g.Sw * c + ch;
                                        float* wrow = wp + ky * kw * c + ch;
                                        for (int kx = 0; kx < kw; kx++)
                                        {
                                            s = Vector512.FusedMultiplyAdd(Vector512.Load(row + kx * c), Vector512.Load(wrow + kx * c), s);
                                        }
                                    }

                                    Requant.Store16(s + Vector512.Load(bias + ch), Vector512.Load(scale + ch), Vector512.Create(w.OutZero), orow + (long)ox * c + ch);
                                }
                            }

                            for (; ch < c; ch++)
                            {
                                float s = 0;
                                for (int ky = 0; ky < kh; ky++)
                                {
                                    for (int kx = 0; kx < kw; kx++)
                                    {
                                        s = MathF.FusedMultiplyAdd(rows[(long)ky * pw * c + ((long)ox * g.Sw + kx) * c + ch], wp[(ky * kw + kx) * c + ch], s);
                                    }
                                }

                                orow[(long)ox * c + ch] = Requant.One(s + bias[ch], scale[ch], w.OutZero);
                            }
                        }

                        ApplyLut(orow, ow * c);
                    }
                }

                ArrayPool<float>.Shared.Return(rowsArr);
                ArrayPool<float>.Shared.Return(accArr);
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Widen(byte* s, float* d, int c)
    {
        int i = 0;
        if (Avx512F.IsSupported)
        {
            for (; i + 16 <= c; i += 16)
            {
                Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(s + i))).Store(d + i);
            }
        }

        for (; i < c; i++)
        {
            d[i] = s[i];
        }
    }
}

/// <summary>ONNX Runtime's <c>QLinearAdd</c>: <c>fma(a, sa/sc, fma(b, sb/sc, zc − fma(sa/sc, za, (sb/sc)·zb)))</c>, rounded.</summary>
internal sealed class QAddStep : Step
{
    private readonly float _ra, _rb, _fixed;
    private readonly float _scale;
    private readonly int _zero;

    public QAddStep(float sa, int za, float sb, int zb, float sc, int zc)
    {
        _ra = sa / sc;
        _rb = sb / sc;
        _fixed = zc - MathF.FusedMultiplyAdd(_ra, za, _rb * zb);
        _scale = sc;
        _zero = zc;
    }

    public override string Kind => "QAdd";

    public override unsafe QValue Run(QValue[] x)
    {
        QValue a = x[0], b = x[1];
        if (a.Length != b.Length)
        {
            throw new NotSupportedException($"QLinearAdd {Name}: broadcasting is not supported.");
        }

        QValue o = QValue.Bytes(a.Shape, a.ChannelsLast, _scale, _zero);
        float ra = _ra, rb = _rb, fx = _fixed;
        fixed (byte* pa0 = a.U8, pb0 = b.U8, po0 = o.U8)
        {
            byte* pa = pa0, pb = pb0, po = po0;
            int len = a.Length;
            Parallelism.For((len + 63) / 64, len, (s, e) =>
            {
                int i = s * 64, end = Math.Min(len, e * 64);
                if (Avx512F.IsSupported)
                {
                    Vector512<float> vra = Vector512.Create(ra), vrb = Vector512.Create(rb), vfx = Vector512.Create(fx);
                    for (; i + 16 <= end; i += 16)
                    {
                        Vector512<float> fa = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(pa + i)));
                        Vector512<float> fb = Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(Vector128.Load(pb + i)));
                        Vector512<float> v = Vector512.FusedMultiplyAdd(fa, vra, Vector512.FusedMultiplyAdd(fb, vrb, vfx));
                        Vector512<int> q = Avx512F.ConvertToVector512Int32(v);
                        q = Vector512.Min(Vector512.Max(q, Vector512<int>.Zero), Vector512.Create(255));
                        Avx512F.ConvertToVector128Byte(q).Store(po + i);
                    }
                }

                for (; i < end; i++)
                {
                    float v = MathF.FusedMultiplyAdd(pa[i], ra, MathF.FusedMultiplyAdd(pb[i], rb, fx));
                    po[i] = (byte)Math.Clamp((int)MathF.Round(v, MidpointRounding.ToEven), 0, 255);
                }
            });
        }

        return o;
    }
}

/// <summary><c>QLinearGlobalAveragePool</c>: <c>float(Σx − zx·n) · (sx / (sy·n))</c>, requantized.</summary>
internal sealed class QGapStep(float sy, int zy) : Step
{
    public override string Kind => "QGap";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int n = a.N, c = a.C, hw = a.Pixels;
        QValue o = QValue.Bytes([n, c, 1, 1], true, sy, zy);
        float k = a.Scale / (sy * hw);
        var sums = new long[c];
        for (int img = 0; img < n; img++)
        {
            Array.Clear(sums);
            byte[] u = a.U8!;
            int baseIdx = img * hw * c;
            for (int p = 0; p < hw; p++)
            {
                int o0 = baseIdx + p * c;
                for (int ch = 0; ch < c; ch++)
                {
                    sums[ch] += u[o0 + ch];
                }
            }

            for (int ch = 0; ch < c; ch++)
            {
                o.U8![img * c + ch] = Requant.One(sums[ch] - (long)a.Zero * hw, k, zy);
            }
        }

        return o;
    }
}

/// <summary>Channel concatenation of byte tensors, each through its requantization table (or copied).</summary>
internal sealed class QConcatStep(byte[]?[] tables, float scale, int zero) : Step
{
    public override string Kind => "QConcat";

    public override QValue Run(QValue[] x)
    {
        QValue a0 = x[0];
        int ctot = x.Sum(v => v.C);
        int[] shape = (int[])a0.Shape.Clone();
        shape[1] = ctot;
        QValue o = QValue.Bytes(shape, true, scale, zero);
        int pixels = a0.N * a0.Pixels;
        byte[] d = o.U8!;
        Parallelism.For(pixels, (long)pixels * ctot, (s, e) =>
        {
            for (int p = s; p < e; p++)
            {
                int off = p * ctot;
                for (int i = 0; i < x.Length; i++)
                {
                    int c = x[i].C;
                    byte[] src = x[i].U8!;
                    byte[]? t = tables[i];
                    if (t is null)
                    {
                        Buffer.BlockCopy(src, p * c, d, off, c);
                    }
                    else
                    {
                        for (int ch = 0; ch < c; ch++)
                        {
                            d[off + ch] = t[src[p * c + ch]];
                        }
                    }

                    off += c;
                }
            }
        });
        return o;
    }
}

/// <summary>
/// <c>QuantizeLinear(Mul(x, gate))</c> with <c>x</c> a byte tensor read through a float table and
/// <c>gate</c> a float <c>[N, C, 1, 1]</c> (a squeeze-excite gate), straight to bytes.
/// </summary>
internal sealed class QMulGateStep(float[] table, float scale, int zero) : Step
{
    public override string Kind => "QMulGate";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0], g = x[1];
        int c = a.C, hw = a.Pixels;
        QValue o = QValue.Bytes(a.Shape, true, scale, zero);
        byte[] s = a.U8!, d = o.U8!;
        float[] gate = g.F!;
        bool perChannel = g.Length == a.N * c;
        Parallelism.For(a.N * hw, (long)a.Length, (b, e) =>
        {
            for (int p = b; p < e; p++)
            {
                int img = p / hw;
                int off = p * c;
                for (int ch = 0; ch < c; ch++)
                {
                    float gv = perChannel ? gate[img * c + ch] : gate[off + ch];
                    d[off + ch] = Requant.Quantize(table[s[off + ch]] * gv, scale, zero);
                }
            }
        });
        return o;
    }
}

/// <summary>Max pool on bytes (valid only through a non-decreasing table, which the compiler checks).</summary>
internal sealed class MaxPoolU8Step(ConvGeometry g) : Step
{
    public override string Kind => "MaxPool";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int n = a.N, h = a.H, w = a.W, c = a.C;
        (int oh, int ow, int pt, int pl) = g.Output(h, w);
        QValue o = QValue.Bytes([n, c, oh, ow], true, a.Scale, a.Zero);
        byte[] s = a.U8!, d = o.U8!;
        Parallelism.For(n * oh, (long)n * oh * ow * c * 4, (b, e) =>
        {
            for (int r = b; r < e; r++)
            {
                int img = r / oh, oy = r - img * oh;
                for (int ox = 0; ox < ow; ox++)
                {
                    Span<byte> dst = d.AsSpan(((img * oh + oy) * ow + ox) * c, c);
                    bool first = true;
                    for (int ky = 0; ky < g.Kh; ky++)
                    {
                        int iy = oy * g.Sh - pt + ky;
                        if ((uint)iy >= (uint)h)
                        {
                            continue;
                        }

                        for (int kx = 0; kx < g.Kw; kx++)
                        {
                            int ix = ox * g.Sw - pl + kx;
                            if ((uint)ix >= (uint)w)
                            {
                                continue;
                            }

                            ReadOnlySpan<byte> src = s.AsSpan(((img * h + iy) * w + ix) * c, c);
                            if (first)
                            {
                                src.CopyTo(dst);
                                first = false;
                            }
                            else
                            {
                                TensorPrimitives.Max(src, dst, dst);
                            }
                        }
                    }
                }
            }
        });
        return o;
    }
}

/// <summary><c>Resize</c> nearest / asymmetric / floor by constant scales, on bytes or floats.</summary>
internal sealed class ResizeNearestStep(float sh, float sw) : Step
{
    public override string Kind => "Resize";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int n = a.N, h = a.H, w = a.W, c = a.C;
        int oh = (int)MathF.Floor(h * sh), ow = (int)MathF.Floor(w * sw);
        QValue o = a.U8 is not null ? QValue.Bytes([n, c, oh, ow], true, a.Scale, a.Zero) : QValue.Floats([n, c, oh, ow], true);
        var xs = new int[ow];
        for (int ox = 0; ox < ow; ox++)
        {
            xs[ox] = Math.Min(w - 1, (int)MathF.Floor(ox / sw));
        }

        Parallelism.For(n * oh, (long)n * oh * ow * c, (b, e) =>
        {
            for (int r = b; r < e; r++)
            {
                int img = r / oh, oy = r - img * oh;
                int iy = Math.Min(h - 1, (int)MathF.Floor(oy / sh));
                for (int ox = 0; ox < ow; ox++)
                {
                    int si = ((img * h + iy) * w + xs[ox]) * c, di = ((img * oh + oy) * ow + ox) * c;
                    if (a.U8 is not null)
                    {
                        Buffer.BlockCopy(a.U8, si, o.U8!, di, c);
                    }
                    else
                    {
                        Array.Copy(a.F!, si, o.F!, di, c);
                    }
                }
            }
        });
        return o;
    }
}

// ───────────────────────────────── float steps ─────────────────────────────────

/// <summary>Float convolution, channels-last: depthwise k×k directly, others as im2col + GEMM.</summary>
internal sealed class FConvStep : Step
{
    private readonly float[] _wT;   // [K][Cout] (depthwise: [taps][C])
    private readonly float[]? _bias;
    private readonly ConvGeometry _g;
    private readonly bool _depthwise;
    private readonly int _cout, _cin;

    public FConvStep(float[] w, float[]? bias, int cout, int cinPerGroup, ConvGeometry g, bool depthwise)
    {
        _g = g;
        _depthwise = depthwise;
        _cout = cout;
        _cin = cinPerGroup;
        _bias = bias;
        int taps = g.Kh * g.Kw;
        int k = depthwise ? taps : cinPerGroup * taps;
        _wT = new float[k * cout];
        for (int c = 0; c < cout; c++)
        {
            for (int ci = 0; ci < (depthwise ? 1 : cinPerGroup); ci++)
            {
                for (int t = 0; t < taps; t++)
                {
                    int kk = depthwise ? t : t * cinPerGroup + ci;
                    _wT[kk * cout + c] = w[(c * (depthwise ? 1 : cinPerGroup) + ci) * taps + t];
                }
            }
        }
    }

    public override string Kind => _depthwise ? "FConvDw" : "FConv";

    public override unsafe QValue Run(QValue[] x)
    {
        QValue a = x[0];
        if (!a.ChannelsLast && !_depthwise && !(_g.Kh * _g.Kw == 1 && _g.Sh == 1 && _g.Sw == 1))
        {
            return _cout % 8 == 0 && Fma.IsSupported ? DirectNchw(a) : Im2ColNchw(a);
        }

        if (!a.ChannelsLast)
        {
            a = ToChannelsLast(a);
        }

        int n = a.N, h = a.H, w = a.W, c = a.C;
        (int oh, int ow, int pt, int pl) = _g.Output(h, w);
        int[] shape = a.Shape.Length == 3 ? [n, _cout, ow] : [n, _cout, oh, ow];
        QValue o = QValue.Floats(shape, true);
        if (_depthwise)
        {
            Depthwise(a, o, oh, ow, pt, pl);
        }
        else if (_g.Kh * _g.Kw == 1 && _g.Sh == 1 && _g.Sw == 1)
        {
            int rows = n * h * w;
            Gemm.Multiply(rows, _cout, c, a.F, c, _wT, _cout, o.F, _cout);
            AddBias(o.F!, rows);
        }
        else
        {
            int k = c * _g.Kh * _g.Kw;
            int rows = n * oh * ow;
            float[] col = ArrayPool<float>.Shared.Rent(rows * k);
            for (int r = 0; r < rows; r++)
            {
                int img = r / (oh * ow), rem = r - img * oh * ow, oy = rem / ow, ox = rem - oy * ow;
                int t = 0;
                for (int ky = 0; ky < _g.Kh; ky++)
                {
                    int iy = oy * _g.Sh - pt + ky;
                    for (int kx = 0; kx < _g.Kw; kx++, t += c)
                    {
                        int ix = ox * _g.Sw - pl + kx;
                        Span<float> d = col.AsSpan(r * k + t, c);
                        if ((uint)iy < (uint)h && (uint)ix < (uint)w)
                        {
                            a.F.AsSpan(((img * h + iy) * w + ix) * c, c).CopyTo(d);
                        }
                        else
                        {
                            d.Clear();
                        }
                    }
                }
            }

            Gemm.Multiply(rows, _cout, k, col, k, _wT, _cout, o.F, _cout);
            ArrayPool<float>.Shared.Return(col);
            AddBias(o.F!, rows);
        }

        if (!ReferenceEquals(a, x[0]))
        {
            a.Release();
        }

        return o;
    }

    /// <summary>
    /// The general path for an NCHW input (the recognizer's stem): the same im2col — rows of
    /// (ky, kx, c), zeros outside — read straight from the planes, without a channels-last copy.
    /// </summary>
    private unsafe QValue Im2ColNchw(QValue a)
    {
        int n = a.N, h = a.H, w = a.W, c = a.C;
        (int oh, int ow, int pt, int pl) = _g.Output(h, w);
        QValue o = QValue.Floats(a.Shape.Length == 3 ? [n, _cout, ow] : [n, _cout, oh, ow], true);
        int kh = _g.Kh, kw = _g.Kw, sh = _g.Sh, sw = _g.Sw;
        int k = c * kh * kw;
        int rows = n * oh * ow;
        float[] col = ArrayPool<float>.Shared.Rent(rows * k);
        fixed (float* src = a.F, pc = col)
        {
            float* s0 = src, c0 = pc;
            Parallelism.For(n * oh, (long)rows * k, (b, e) =>
            {
                for (int r = b; r < e; r++)
                {
                    int img = r / oh, oy = r - img * oh;
                    float* d = c0 + (long)r * ow * k;
                    for (int ox = 0; ox < ow; ox++)
                    {
                        for (int ky = 0; ky < kh; ky++)
                        {
                            int iy = oy * sh - pt + ky;
                            for (int kx = 0; kx < kw; kx++)
                            {
                                int ix = ox * sw - pl + kx;
                                if ((uint)iy < (uint)h && (uint)ix < (uint)w)
                                {
                                    float* p = s0 + ((long)img * c * h + iy) * w + ix;
                                    for (int ch = 0; ch < c; ch++)
                                    {
                                        *d++ = p[(long)ch * h * w];
                                    }
                                }
                                else
                                {
                                    for (int ch = 0; ch < c; ch++)
                                    {
                                        *d++ = 0f;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }

        Gemm.Multiply(rows, _cout, k, col, k, _wT, _cout, o.F, _cout);
        ArrayPool<float>.Shared.Return(col);
        AddBias(o.F!, rows);
        return o;
    }

    /// <summary>
    /// A direct convolution of an NCHW input with few input channels (the recognizer's stem) into
    /// channels-last output: per output, the chain the im2col GEMM computes — fused multiply-adds
    /// from zero over (ky, kx, c) in order, taps outside the image skipped (they add a zero
    /// product), then the bias — eight output channels a vector and eight pixels at once.
    /// </summary>
    private unsafe QValue DirectNchw(QValue a)
    {
        int n = a.N, h = a.H, w = a.W, c = a.C;
        (int oh, int ow, int pt, int pl) = _g.Output(h, w);
        QValue o = QValue.Floats(a.Shape.Length == 3 ? [n, _cout, ow] : [n, _cout, oh, ow], true);
        int kh = _g.Kh, kw = _g.Kw, sh = _g.Sh, sw = _g.Sw, cout = _cout, k = c * kh * kw;
        int oxLo = Math.Min(ow, (pl + sw - 1) / sw), oxHi = w - kw + pl < 0 ? oxLo : Math.Max(oxLo, Math.Min(ow, (w - kw + pl) / sw + 1));
        float[] bias = _bias ?? new float[cout];
        float[] src = a.F!, dst = o.F!, wt = _wT;
        Parallelism.For(n * oh, (long)n * oh * ow * k * cout, (b, e) =>
        {
            long* bases = stackalloc long[k];
            int* kxs = stackalloc int[k];
            int* rows = stackalloc int[k];
            fixed (float* ps = src, pd = dst, pw = wt, pb = bias)
            {
                for (int r = b; r < e; r++)
                {
                    int img = r / oh, oy = r - img * oh, nt = 0;
                    for (int ky = 0; ky < kh; ky++)
                    {
                        int iy = oy * sh - pt + ky;
                        if ((uint)iy >= (uint)h)
                        {
                            continue;
                        }

                        for (int kx = 0; kx < kw; kx++)
                        {
                            for (int ch = 0; ch < c; ch++)
                            {
                                bases[nt] = ((long)(img * c + ch) * h + iy) * w + kx - pl;
                                kxs[nt] = kx;
                                rows[nt++] = ((ky * kw) + kx) * c + ch;
                            }
                        }
                    }

                    float* orow = pd + (long)(img * oh + oy) * ow * cout;
                    for (int cb = 0; cb < cout; cb += 8)
                    {
                        Vector256<float> bv = Vector256.Load(pb + cb);
                        int ox = 0;
                        for (; ox < ow; ox++)
                        {
                            if (ox >= oxLo && ox + 8 <= oxHi)
                            {
                                Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default, s4 = default, s5 = default, s6 = default, s7 = default;
                                long x0 = (long)ox * sw;
                                for (int t = 0; t < nt; t++)
                                {
                                    Vector256<float> wv = Vector256.Load(pw + (rows[t] * cout) + cb);
                                    float* p = ps + bases[t] + x0;
                                    s0 = Fma.MultiplyAdd(Vector256.Create(p[0]), wv, s0);
                                    s1 = Fma.MultiplyAdd(Vector256.Create(p[sw]), wv, s1);
                                    s2 = Fma.MultiplyAdd(Vector256.Create(p[2 * sw]), wv, s2);
                                    s3 = Fma.MultiplyAdd(Vector256.Create(p[3 * sw]), wv, s3);
                                    s4 = Fma.MultiplyAdd(Vector256.Create(p[4 * sw]), wv, s4);
                                    s5 = Fma.MultiplyAdd(Vector256.Create(p[5 * sw]), wv, s5);
                                    s6 = Fma.MultiplyAdd(Vector256.Create(p[6 * sw]), wv, s6);
                                    s7 = Fma.MultiplyAdd(Vector256.Create(p[7 * sw]), wv, s7);
                                }

                                float* od = orow + ((long)ox * cout) + cb;
                                (s0 + bv).Store(od);
                                (s1 + bv).Store(od + cout);
                                (s2 + bv).Store(od + (2 * cout));
                                (s3 + bv).Store(od + (3 * cout));
                                (s4 + bv).Store(od + (4 * cout));
                                (s5 + bv).Store(od + (5 * cout));
                                (s6 + bv).Store(od + (6 * cout));
                                (s7 + bv).Store(od + (7 * cout));
                                ox += 7;
                                continue;
                            }

                            Vector256<float> sum = default;
                            for (int t = 0; t < nt; t++)
                            {
                                int ix = ox * sw - pl + kxs[t];
                                if ((uint)ix < (uint)w)
                                {
                                    sum = Fma.MultiplyAdd(Vector256.Create(ps[bases[t] + ((long)ox * sw)]), Vector256.Load(pw + (rows[t] * cout) + cb), sum);
                                }
                            }

                            (sum + bv).Store(orow + ((long)ox * cout) + cb);
                        }
                    }
                }
            }
        });
        return o;
    }

    private void AddBias(float[] o, int rows)
    {
        if (_bias is null)
        {
            return;
        }

        for (int r = 0; r < rows; r++)
        {
            TensorPrimitives.Add(o.AsSpan(r * _cout, _cout), _bias, o.AsSpan(r * _cout, _cout));
        }
    }

    /// <summary>
    /// Depthwise convolution, channels-last: per output, the bias then one fused multiply-add per
    /// tap inside the image, in (ky, kx) order. Sixteen channels a vector; a 3×3 (or smaller)
    /// kernel's taps are held in registers for a row, and outputs whose taps are all inside skip
    /// the bounds tests — the same chain, so the same bits.
    /// </summary>
    private unsafe void Depthwise(QValue a, QValue o, int oh, int ow, int pt, int pl)
    {
        int n = a.N, h = a.H, w = a.W, c = a.C;
        int kh = _g.Kh, kw = _g.Kw, sh = _g.Sh, sw = _g.Sw;
        float[] src = a.F!, dst = o.F!, wt = _wT;
        float[] bias = _bias ?? new float[c];
        int taps = kh * kw;
        // ox range whose taps are all inside horizontally.
        int oxLo = Math.Min(ow, (pl + sw - 1) / sw), oxHi = w - kw + pl < 0 ? oxLo : Math.Max(oxLo, Math.Min(ow, (w - kw + pl) / sw + 1));
        Parallelism.For(n * oh, (long)n * oh * ow * c * taps, (b, e) =>
        {
            Vector512<float>* wv = stackalloc Vector512<float>[taps];
            long* off = stackalloc long[taps];
            int* kxs = stackalloc int[taps];
            fixed (float* ps = src, pd = dst, pw = wt, pb = bias)
            {
                for (int r = b; r < e; r++)
                {
                    int img = r / oh, oy = r - img * oh;
                    int ch = 0;
                    for (; ch + 16 <= c; ch += 16)
                    {
                        // The taps of this output row that fall inside vertically, in (ky, kx) order.
                        int nt = 0;
                        for (int t = 0; t < taps; t++)
                        {
                            int ky = t / kw, kx = t - ky * kw, iy = oy * sh - pt + ky;
                            if ((uint)iy < (uint)h)
                            {
                                wv[nt] = Vector512.Load(pw + t * c + ch);
                                kxs[nt] = kx;
                                off[nt++] = ((long)(img * h + iy) * w + kx) * c + ch;
                            }
                        }

                        Vector512<float> bv = Vector512.Load(pb + ch);
                        for (int ox = 0; ox < ow; ox++)
                        {
                            float* od = pd + ((long)(img * oh + oy) * ow + ox) * c + ch;
                            long xo = (long)(ox * sw - pl) * c;
                            Vector512<float> s = bv;
                            if (ox >= oxLo && ox < oxHi)
                            {
                                for (int t = 0; t < nt; t++)
                                {
                                    s = Vector512.FusedMultiplyAdd(Vector512.Load(ps + off[t] + xo), wv[t], s);
                                }
                            }
                            else
                            {
                                for (int t = 0; t < nt; t++)
                                {
                                    int ix = ox * sw - pl + kxs[t];
                                    if ((uint)ix < (uint)w)
                                    {
                                        s = Vector512.FusedMultiplyAdd(Vector512.Load(ps + off[t] + xo), wv[t], s);
                                    }
                                }
                            }

                            s.Store(od);
                        }
                    }

                    for (int ox = 0; ox < ow && ch < c; ox++)
                    {
                        float* od = pd + ((long)(img * oh + oy) * ow + ox) * c;
                        int ch2 = ch;
                        for (; ch2 + 16 <= c; ch2 += 16)
                        {
                            Vector512<float> s = Vector512.Load(pb + ch2);
                            for (int ky = 0; ky < kh; ky++)
                            {
                                int iy = oy * sh - pt + ky;
                                if ((uint)iy >= (uint)h)
                                {
                                    continue;
                                }

                                for (int kx = 0; kx < kw; kx++)
                                {
                                    int ix = ox * sw - pl + kx;
                                    if ((uint)ix >= (uint)w)
                                    {
                                        continue;
                                    }

                                    s = Vector512.FusedMultiplyAdd(Vector512.Load(ps + ((long)(img * h + iy) * w + ix) * c + ch2), Vector512.Load(pw + (ky * kw + kx) * c + ch2), s);
                                }
                            }

                            s.Store(od + ch2);
                        }

                        for (; ch2 < c; ch2++)
                        {
                            float s = pb[ch2];
                            for (int ky = 0; ky < kh; ky++)
                            {
                                int iy = oy * sh - pt + ky;
                                for (int kx = 0; kx < kw; kx++)
                                {
                                    int ix = ox * sw - pl + kx;
                                    if ((uint)iy < (uint)h && (uint)ix < (uint)w)
                                    {
                                        s = MathF.FusedMultiplyAdd(ps[((long)(img * h + iy) * w + ix) * c + ch2], pw[(ky * kw + kx) * c + ch2], s);
                                    }
                                }
                            }

                            od[ch2] = s;
                        }
                    }
                }
            }
        });
    }

    internal static QValue ToChannelsLast(QValue a)
    {
        QValue o = QValue.Floats(a.Shape, true);
        int c = a.C, hw = a.Pixels;
        for (int img = 0; img < a.N; img++)
        {
            for (int ch = 0; ch < c; ch++)
            {
                int s0 = (img * c + ch) * hw, d0 = img * hw * c + ch;
                for (int p = 0; p < hw; p++)
                {
                    o.F![d0 + p * c] = a.F![s0 + p];
                }
            }
        }

        return o;
    }
}

/// <summary>Float element-wise unary operators (ONNX Runtime's formulas).</summary>
internal enum FUnary
{
    Relu,
    Sigmoid,
    HardSigmoid,
    GeluTanh,
}

internal static class FloatOps
{
    /// <summary>One value of a unary operator (also how byte tables are built).</summary>
    public static float Apply(FUnary op, float v, float alpha, float beta) => op switch
    {
        FUnary.Relu => MathF.Max(v, 0f),
        FUnary.Sigmoid => (float)(1.0 / (1.0 + Math.Exp(-(double)v))),
        FUnary.HardSigmoid => MathF.Max(0f, MathF.Min(1f, alpha * v + beta)),
        FUnary.GeluTanh => MlasMath.Gelu(v),
        _ => throw new ArgumentOutOfRangeException(nameof(op)),
    };
}

internal sealed class FUnaryStep(FUnary op, float alpha, float beta) : Step
{
    public override string Kind => op.ToString();

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        QValue o = QValue.Floats(a.Shape, a.ChannelsLast);
        float[] s = a.F!, d = o.F!;
        switch (op)
        {
            case FUnary.Relu:
                TensorPrimitives.Max(s.AsSpan(0, a.Length), 0f, d.AsSpan(0, a.Length));
                break;
            case FUnary.GeluTanh:
                Parallelism.For(a.Length, a.Length * 2L, (b, e) => MlasMath.Gelu(s.AsSpan(b, e - b), d.AsSpan(b, e - b)));
                break;
            default:
                Parallelism.For(a.Length, a.Length * 8L, (b, e) =>
                {
                    for (int i = b; i < e; i++)
                    {
                        d[i] = FloatOps.Apply(op, s[i], alpha, beta);
                    }
                });
                break;
        }

        return o;
    }
}

/// <summary>
/// <c>Add(DequantizeLinear(x), DequantizeLinear(y))</c> of two same-shaped tensors, each input either
/// bytes read through its dequantization table or floats: <c>tA[x] + tB[y]</c>, one pass instead of
/// two materializations and an add, the same float sum.
/// </summary>
internal sealed class FLutAddStep(float[]? ta, float[]? tb) : Step
{
    public override string Kind => "Add";

    public override unsafe QValue Run(QValue[] x)
    {
        QValue a = x[0], b = x[1];
        if (a.Length != b.Length || a.ChannelsLast != b.ChannelsLast)
        {
            throw new NotSupportedException($"Add {Name}: inputs of different shapes or layouts.");
        }

        QValue o = QValue.Floats(a.Shape, a.ChannelsLast);
        Parallelism.For(a.Length, a.Length / 4, (s, e) =>
        {
            fixed (float* pta = ta, ptb = tb, fa = a.F, fb = b.F, d = o.F)
            fixed (byte* ua = a.U8, ub = b.U8)
            {
                int i = s;
                if (Avx2.IsSupported)
                {
                    for (; i <= e - 8; i += 8)
                    {
                        Vector256<float> va = pta != null ? Avx2.GatherVector256(pta, Avx2.ConvertToVector256Int32(ua + i), 4) : Avx.LoadVector256(fa + i);
                        Vector256<float> vb = ptb != null ? Avx2.GatherVector256(ptb, Avx2.ConvertToVector256Int32(ub + i), 4) : Avx.LoadVector256(fb + i);
                        Avx.Store(d + i, va + vb);
                    }
                }

                for (; i < e; i++)
                {
                    d[i] = (pta != null ? pta[ua[i]] : fa[i]) + (ptb != null ? ptb[ub[i]] : fb[i]);
                }
            }
        });
        return o;
    }
}

/// <summary>Float Add / Mul with the broadcasts these graphs use.</summary>
internal sealed class FBinaryStep(bool mul, float[]? constant) : Step
{
    public override string Kind => mul ? "Mul" : "Add";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        QValue o = QValue.Floats(a.Shape, a.ChannelsLast);
        Span<float> d = o.F.AsSpan(0, a.Length), s = a.F.AsSpan(0, a.Length);
        if (constant is not null)
        {
            int inner = constant.Length;
            if (inner == 1)
            {
                if (mul) TensorPrimitives.Multiply(s, constant[0], d);
                else TensorPrimitives.Add(s, constant[0], d);
            }
            else
            {
                for (int i = 0; i < a.Length; i += inner)
                {
                    if (mul) TensorPrimitives.Multiply(s.Slice(i, inner), constant, d.Slice(i, inner));
                    else TensorPrimitives.Add(s.Slice(i, inner), constant, d.Slice(i, inner));
                }
            }

            return o;
        }

        QValue b = x[1];
        if (b.Length == a.Length)
        {
            if (mul) TensorPrimitives.Multiply(s, b.F.AsSpan(0, a.Length), d);
            else TensorPrimitives.Add(s, b.F.AsSpan(0, a.Length), d);
            return o;
        }

        if (a.ChannelsLast && b.Length == a.N * a.C)
        {
            int c = a.C, hw = a.Pixels;
            for (int p = 0; p < a.N * hw; p++)
            {
                ReadOnlySpan<float> g = b.F.AsSpan(p / hw * c, c);
                if (mul) TensorPrimitives.Multiply(s.Slice(p * c, c), g, d.Slice(p * c, c));
                else TensorPrimitives.Add(s.Slice(p * c, c), g, d.Slice(p * c, c));
            }

            return o;
        }

        throw new NotSupportedException($"{Kind} {Name}: unsupported broadcast {string.Join('x', a.Shape)} by {string.Join('x', b.Shape)}.");
    }
}

/// <summary>
/// Mean over H and W (<c>GlobalAveragePool</c>, <c>ReduceMean</c> axes 2,3) or over H alone (axes 2).
/// Over H·W it reproduces ONNX Runtime's float sum exactly: <c>ReduceMean</c> is Eigen's
/// vectorized <c>sum()</c> of each NCHW channel row (SSE packets of four: the elements before the
/// row's first 16-byte boundary are added last, two packet accumulators over pairs of packets,
/// then a fifth packet if one is left, the horizontal <c>(a0+a2)+(a1+a3)</c>, the unaligned head
/// and the tail), then a division by H·W. The detector's squeeze-excite means feed a
/// requantization, so a different order would move bytes.
/// </summary>
/// <remarks>With <c>sequential</c>, ONNX Runtime's order at <c>ORT_ENABLE_ALL</c> instead (<see cref="MeanOrder.All"/>).</remarks>
internal sealed class FMeanStep(bool overWidth, bool keepDims, bool sequential = false) : Step
{
    public override string Kind => "Mean";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int n = a.N, c = a.C, h = a.H, w = a.W;
        float[] s = a.F!;
        if (overWidth)
        {
            QValue o = QValue.Floats(keepDims ? [n, c, 1, 1] : [n, c], true);
            int hw = h * w;
            if (sequential)
            {
                // Channels-last rows of c values: each lane accumulates its channel in pixel order.
                for (int img = 0; img < n; img++)
                {
                    Span<float> d = o.F.AsSpan(img * c, c);
                    s.AsSpan(img * hw * c, c).CopyTo(d);
                    for (int p = 1; p < hw; p++)
                    {
                        TensorPrimitives.Add(d, s.AsSpan((img * hw + p) * c, c), d);
                    }

                    TensorPrimitives.Divide(d, (float)hw, d);
                }

                return o;
            }

            Parallelism.For(n * c, (long)n * c * hw, (b, e) =>
            {
                for (int i = b; i < e; i++)
                {
                    int img = i / c, ch = i - img * c;
                    o.F![i] = EigenSum(s, img * hw * c + ch, c, hw, (long)i * hw) / hw;
                }
            });
            return o;
        }
        else
        {
            QValue o = QValue.Floats(keepDims ? [n, c, 1, w] : [n, c, w], true);
            for (int img = 0; img < n; img++)
            {
                for (int xw = 0; xw < w; xw++)
                {
                    Span<float> d = o.F.AsSpan((img * w + xw) * c, c);
                    d.Clear();
                    for (int y = 0; y < h; y++)
                    {
                        TensorPrimitives.Add(d, s.AsSpan(((img * h + y) * w + xw) * c, c), d);
                    }

                    TensorPrimitives.Divide(d, h, d);
                }
            }

            return o;
        }
    }

    /// <summary>Eigen's SSE <c>redux</c> sum of <paramref name="count"/> values <paramref name="stride"/> apart, whose NCHW position is <paramref name="nchwOffset"/>.</summary>
    internal static float EigenSum(float[] x, int start, int stride, int count, long nchwOffset)
    {
        int head = (int)((4 - (nchwOffset & 3)) & 3);
        head = Math.Min(head, count);
        int size2 = (count - head) / 8 * 8, size1 = (count - head) / 4 * 4;
        int end2 = head + size2, end1 = head + size1;
        float At(int i) => x[start + i * stride];
        if (size1 == 0)
        {
            float r = At(0);
            for (int i = 1; i < count; i++)
            {
                r += At(i);
            }

            return r;
        }

        float p0 = At(head), p1 = At(head + 1), p2 = At(head + 2), p3 = At(head + 3);
        if (size1 > 4)
        {
            float q0 = At(head + 4), q1 = At(head + 5), q2 = At(head + 6), q3 = At(head + 7);
            for (int i = head + 8; i < end2; i += 8)
            {
                p0 += At(i);
                p1 += At(i + 1);
                p2 += At(i + 2);
                p3 += At(i + 3);
                q0 += At(i + 4);
                q1 += At(i + 5);
                q2 += At(i + 6);
                q3 += At(i + 7);
            }

            p0 += q0;
            p1 += q1;
            p2 += q2;
            p3 += q3;
            if (end1 > end2)
            {
                p0 += At(end2);
                p1 += At(end2 + 1);
                p2 += At(end2 + 2);
                p3 += At(end2 + 3);
            }
        }

        float res = (p0 + p2) + (p1 + p3);
        for (int i = 0; i < head; i++)
        {
            res += At(i);
        }

        for (int i = end1; i < count; i++)
        {
            res += At(i);
        }

        return res;
    }
}

/// <summary><c>ConvTranspose</c> with kernel = stride, no padding, group 1 (the DB head's 2× upsampling).</summary>
internal sealed class FConvTransposeStep : Step
{
    private readonly float[] _w; // [Cin][kh·kw·Cout] as (ky, kx, co)
    private readonly int _cin, _cout, _k;

    private readonly float[]? _bias;
    private readonly FUnary? _act;

    public FConvTransposeStep(float[] w, int cin, int cout, int k, float[]? bias = null, FUnary? act = null)
    {
        _bias = bias;
        _act = act;
        _cin = cin;
        _cout = cout;
        _k = k;
        _w = new float[cin * k * k * cout];
        for (int ci = 0; ci < cin; ci++)
        {
            for (int co = 0; co < cout; co++)
            {
                for (int t = 0; t < k * k; t++)
                {
                    _w[ci * k * k * cout + t * cout + co] = w[(ci * cout + co) * k * k + t];
                }
            }
        }
    }

    public override string Kind => "ConvTranspose";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int n = a.N, h = a.H, w = a.W;
        int oh = h * _k, ow = w * _k, cols = _k * _k * _cout;
        QValue o = QValue.Floats([n, _cout, oh, ow], true);
        int rows = n * h * w, k = _k, cout = _cout, span = k * cout;
        float[] d = o.F!;
        if (cols == 4 && Fma.IsSupported && Avx.IsSupported)
        {
            Direct4(a.F!, d, n, h, w);
            return o;
        }

        float[] tmp = ArrayPool<float>.Shared.Rent(rows * cols);
        Gemm.Multiply(rows, cols, _cin, a.F, _cin, _w, cols, tmp, cols);
        // Input pixel (y, x)'s kernel row ky is k·cout contiguous floats of output row y·k + ky.
        Parallelism.For(n * h, (long)rows * cols, (b, e) =>
        {
            for (int iy = b; iy < e; iy++)
            {
                int img = iy / h, y = iy - img * h;
                for (int xx = 0; xx < w; xx++)
                {
                    int r = iy * w + xx;
                    for (int ky = 0; ky < k; ky++)
                    {
                        Span<float> od = d.AsSpan(((img * oh + y * k + ky) * ow + xx * k) * cout, span);
                        tmp.AsSpan(r * cols + ky * span, span).CopyTo(od);
                        Epilogue(od);
                    }
                }
            }
        });
        ArrayPool<float>.Shared.Return(tmp);
        return o;
    }

    /// <summary>The fused bias and activation over a run of whole output pixels.</summary>
    private void Epilogue(Span<float> v)
    {
        if (_bias is null)
        {
            return;
        }

        for (int i = 0; i < v.Length; i += _cout)
        {
            Span<float> px = v.Slice(i, _cout);
            TensorPrimitives.Add(px, _bias, px);
        }

        if (_act == FUnary.Relu)
        {
            TensorPrimitives.Max(v, 0f, v);
        }
        else if (_act is FUnary a)
        {
            for (int i = 0; i < v.Length; i++)
            {
                v[i] = FloatOps.Apply(a, v[i], 0, 0);
            }
        }
    }

    /// <summary>Writes one input pixel's four sums (k·k·cout = 4) to their output pixels, bias and activation applied.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private unsafe void Put(float* pd, int oh, int ow, int img, int y, int xx, Vector128<float> s, Vector128<float> bias)
    {
        int k = _k, cout = _cout;
        if (_bias is not null)
        {
            s += bias;
            if (_act == FUnary.Relu)
            {
                s = Vector128.Max(s, Vector128<float>.Zero);
            }
            else if (_act is FUnary a)
            {
                s = Vector128.Create(FloatOps.Apply(a, s[0], 0, 0), FloatOps.Apply(a, s[1], 0, 0), FloatOps.Apply(a, s[2], 0, 0), FloatOps.Apply(a, s[3], 0, 0));
            }
        }

        for (int t = 0; t < 4; t++)
        {
            int ky = t / (k * cout), rest = t - ky * k * cout;
            pd[((long)(img * oh + y * k + ky) * ow + xx * k) * cout + rest] = s.GetElement(t);
        }
    }

    /// <summary>
    /// Four output columns (k·k·cout = 4, the probability head's 2×2 to one channel): per input
    /// pixel the product's four sums as one 128-bit chain from zero over the input channels in
    /// order — the GEMM's chain — written straight to their output pixels.
    /// </summary>
    private unsafe void Direct4(float[] src, float[] dst, int n, int h, int w)
    {
        int cin = _cin, k = _k, cout = _cout, oh = h * k, ow = w * k;
        float[] wt = _w;
        Vector128<float> bv = Vector128<float>.Zero;
        if (_bias is not null)
        {
            Span<float> b4 = stackalloc float[4];
            for (int t = 0; t < 4; t++)
            {
                b4[t] = _bias[t % cout];
            }

            bv = Vector128.Create<float>(b4);
        }

        Parallelism.For(n * h, (long)n * h * w * cin * 4, (b, e) =>
        {
            fixed (float* ps = src, pd = dst, pw = wt)
            {
                for (int iy = b; iy < e; iy++)
                {
                    int img = iy / h, y = iy - img * h;
                    int xx = 0;
                    for (; xx + 4 <= w; xx += 4)
                    {
                        float* a = ps + ((long)iy * w + xx) * cin;
                        Vector128<float> s0 = Vector128<float>.Zero, s1 = s0, s2 = s0, s3 = s0;
                        for (int ci = 0; ci < cin; ci++)
                        {
                            Vector128<float> wv = Vector128.Load(pw + ci * 4);
                            s0 = Fma.MultiplyAdd(Vector128.Create(a[ci]), wv, s0);
                            s1 = Fma.MultiplyAdd(Vector128.Create(a[cin + ci]), wv, s1);
                            s2 = Fma.MultiplyAdd(Vector128.Create(a[(2 * cin) + ci]), wv, s2);
                            s3 = Fma.MultiplyAdd(Vector128.Create(a[(3 * cin) + ci]), wv, s3);
                        }

                        Put(pd, oh, ow, img, y, xx, s0, bv);
                        Put(pd, oh, ow, img, y, xx + 1, s1, bv);
                        Put(pd, oh, ow, img, y, xx + 2, s2, bv);
                        Put(pd, oh, ow, img, y, xx + 3, s3, bv);
                    }

                    for (; xx < w; xx++)
                    {
                        float* a = ps + ((long)iy * w + xx) * cin;
                        Vector128<float> s = Vector128<float>.Zero;
                        for (int ci = 0; ci < cin; ci++)
                        {
                            s = Fma.MultiplyAdd(Vector128.Create(a[ci]), Vector128.Load(pw + ci * 4), s);
                        }

                        Put(pd, oh, ow, img, y, xx, s, bv);
                    }
                }
            }
        });
    }
}

/// <summary>Float channel concatenation.</summary>
internal sealed class FConcatStep : Step
{
    public override string Kind => "Concat";

    public override QValue Run(QValue[] x)
    {
        int ctot = x.Sum(v => v.C);
        int[] shape = (int[])x[0].Shape.Clone();
        shape[1] = ctot;
        QValue o = QValue.Floats(shape, true);
        int pixels = x[0].N * x[0].Pixels;
        for (int p = 0; p < pixels; p++)
        {
            int off = p * ctot;
            foreach (QValue v in x)
            {
                Array.Copy(v.F!, p * v.C, o.F!, off, v.C);
                off += v.C;
            }
        }

        return o;
    }
}

/// <summary><c>MatMul</c> of a row-major float tensor by a constant matrix, with an optional bias row.</summary>
internal sealed class FMatMulStep(float[] w, int k, int m) : Step
{
    public override string Kind => "MatMul";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int rows = a.Length / k;
        int[] shape = (int[])a.Shape.Clone();
        shape[^1] = m;
        QValue o = QValue.Floats(shape, false);
        Gemm.Multiply(rows, m, k, a.F, k, w, m, o.F, m);
        return o;
    }
}

/// <summary>Softmax over the last axis of a row-major tensor.</summary>
internal sealed class FSoftmaxStep : Step
{
    public override string Kind => "Softmax";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        int inner = a.Shape[^1], rows = a.Length / inner;
        QValue o = QValue.Floats(a.Shape, false);
        for (int r = 0; r < rows; r++)
        {
            TensorPrimitives.SoftMax(a.F.AsSpan(r * inner, inner), o.F.AsSpan(r * inner, inner));
        }

        return o;
    }
}

/// <summary>
/// <c>Transpose(perm=[0,2,1])</c> of a channels-last NCL tensor: its storage already is the
/// row-major NLC result, so this is a relabelling.
/// </summary>
internal sealed class RelabelStep : Step
{
    public override string Kind => "Transpose";

    public override QValue Run(QValue[] x)
    {
        QValue a = x[0];
        return a.Alias([a.Shape[0], a.Shape[2], a.Shape[1]], false);
    }
}
