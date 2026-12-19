using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NanoOcr.Core;

namespace NanoOcr.Onnx;

internal static partial class Operators
{
    /// <summary>
    /// Whether <see cref="DirectConv"/> takes a convolution: an ordinary (one-group) convolution with a spatial kernel
    /// and few output channels — the CNNs' stems (one gray channel, 16-32 filters) and the line refiner's 3×3 layers
    /// (16-48 channels in, 32-64 out) — on 512-bit machines. Those are where im2col + GEMM loses: the product has
    /// 16-64 rows, so packing each strip of im2col columns is amortized over few rows, and a strided im2col is a
    /// scalar gather of <c>k</c> floats per output pixel.
    /// </summary>
    private static bool UsesDirectConv(ConvParams p) =>
        Gemm.Wide && p.Group == 1 && p.M % 8 == 0 && p.M <= 64 && p.Kh * p.Kw > 1 && p.Cg * p.Kh * p.Kw <= 512 && p.Ow >= 16;

    /// <summary>
    /// Direct convolution, without im2col. Each input image's channels are copied into zero-padded, stride-phase-split
    /// planes (<see cref="PadPhases"/>, as <see cref="Depthwise"/> uses), so for every tap the inputs of consecutive
    /// output columns are consecutive floats; then a tile of eight output channels by up to three vectors of output
    /// columns is held in registers while every tap streams past it — one vector load per column vector and one
    /// broadcast weight per channel per tap.
    /// </summary>
    /// <remarks>
    /// Every output is the same chain as the im2col + GEMM path computes: the bias, then one fused multiply-add per
    /// tap in im2col's row order (channel, kernel row, kernel column), padded taps included (they add <c>0·w</c>, as the
    /// zeroed im2col entries do). So the results are bit-identical to <see cref="GroupedGemm"/>'s (and to
    /// <see cref="Depthwise"/>'s for the one-channel stems, whose chain is the same). The idea is the sibling ports'
    /// depthwise kernel (PicoOCR's <c>Depthwise</c>, the phase-split scratch plane) widened to many filters over many
    /// channels, the way a GEMM micro-kernel blocks rows.
    /// </remarks>
    private static unsafe void DirectConv(float[] input, float[] weight, float[]? bias, float[] output, int n, ConvParams p, Epilogue epilogue)
    {
        int taps = p.Cg * p.Kh * p.Kw;
        int hp = ((p.Oh - 1) * p.Sh) + ((p.Kh - 1) * p.Dh) + 1;
        int wp = ((p.Ow - 1) * p.Sw) + ((p.Kw - 1) * p.Dw) + 1;
        int wq = ((wp + p.Sw - 1) / p.Sw) + 16;
        int chan = p.Sw * hp * wq;
        int planeIn = p.H * p.W, planeOut = p.Oh * p.Ow;

        // Tap offsets into the padded channels, in im2col's row order; weights repacked [M/8][taps][8] so the eight
        // broadcasts of one tap are consecutive.
        int[] toff = new int[taps];
        for (int c = 0, t = 0; c < p.Cg; c++)
        {
            for (int ky = 0; ky < p.Kh; ky++)
            {
                for (int kx = 0; kx < p.Kw; kx++, t++)
                {
                    int col = kx * p.Dw;
                    toff[t] = (c * chan) + ((col % p.Sw) * hp * wq) + (ky * p.Dh * wq) + (col / p.Sw);
                }
            }
        }

        int blocks = p.M / 8;
        float[] wpk = System.Buffers.ArrayPool<float>.Shared.Rent(p.M * taps);
        float[] bb = new float[p.M];
        for (int mb = 0; mb < blocks; mb++)
        {
            for (int t = 0; t < taps; t++)
            {
                for (int j = 0; j < 8; j++)
                {
                    wpk[(((mb * taps) + t) * 8) + j] = weight[(((mb * 8) + j) * taps) + t];
                }
            }
        }

        if (bias is not null)
        {
            Array.Copy(bias, bb, p.M);
        }

        int nvec = (p.Ow + 15) / 16;
        int[] xs = new int[nvec];
        for (int v = 0; v < nvec; v++)
        {
            xs[v] = Math.Min(16 * v, p.Ow - 16);
        }

        // Rows of one image per job: whole images when the batch fills the workers, bands of rows otherwise.
        int workers = Parallelism.Workers;
        int bands = n >= workers ? 1 : Math.Clamp((workers * 4) / n, 1, p.Oh);
        int bandRows = (p.Oh + bands - 1) / bands;
        bands = (p.Oh + bandRows - 1) / bandRows;
        long work = (long)n * p.M * planeOut * taps;
        Parallelism.For(n * bands, work, (s, e) =>
        {
            float[] pad = System.Buffers.ArrayPool<float>.Shared.Rent((p.Cg * chan) + 64);
            fixed (float* pp = pad)
            fixed (float* pw = wpk)
            fixed (float* pbias = bb)
            fixed (int* pt = toff)
            fixed (float* po = output)
            {
                int padded = -1;
                for (int job = s; job < e; job++)
                {
                    int b = job / bands, band = job % bands;
                    int oy0 = band * bandRows, oy1 = Math.Min(p.Oh, oy0 + bandRows);
                    if (oy0 >= oy1)
                    {
                        continue;
                    }

                    // Only the padded rows this band reads (all of them when the image is one job).
                    int y0 = oy0 * p.Sh, y1 = ((oy1 - 1) * p.Sh) + ((p.Kh - 1) * p.Dh) + 1;
                    if (padded != b || bands > 1)
                    {
                        for (int c = 0; c < p.Cg; c++)
                        {
                            PadPhases(input.AsSpan((((b * p.C) + c) * planeIn), planeIn), p, hp, wq, pad.AsSpan(c * chan, chan), y0, y1);
                        }

                        padded = b;
                    }

                    // The band's column vectors, row by row: a row's vectors start at 0, 16, 32, ..., the last one
                    // overlapping its neighbour when the width is not a multiple of 16 (each column is computed from
                    // scratch, so the overlap rewrites the same values). They are taken three at a time across row
                    // ends, so a narrow row does not leave the kernel a one- or two-vector remainder per row.
                    float* ob = po + ((long)b * p.M * planeOut);
                    int count = (oy1 - oy0) * nvec;
                    for (int i = 0; i < count; i += 3)
                    {
                        int left = Math.Min(3, count - i);
                        int x0 = Input(i), x1 = left > 1 ? Input(i + 1) : 0, x2 = left > 2 ? Input(i + 2) : 0;
                        int d0 = Output(i), d1 = left > 1 ? Output(i + 1) : 0, d2 = left > 2 ? Output(i + 2) : 0;
                        for (int mb = 0; mb < blocks; mb++)
                        {
                            float* o = ob + ((long)mb * 8 * planeOut);
                            float* w = pw + ((long)mb * taps * 8);
                            switch (left)
                            {
                                case 3: Direct8x3(pp + x0, pp + x1, pp + x2, pt, taps, w, pbias + (mb * 8), o + d0, o + d1, o + d2, planeOut); break;
                                case 2: Direct8x2(pp + x0, pp + x1, pt, taps, w, pbias + (mb * 8), o + d0, o + d1, planeOut); break;
                                default: Direct8x1(pp + x0, pt, taps, w, pbias + (mb * 8), o + d0, planeOut); break;
                            }
                        }
                    }

                    if (!epilogue.IsEmpty)
                    {
                        for (int oy = oy0; oy < oy1; oy++)
                        {
                            for (int m = 0; m < p.M; m++)
                            {
                                int at = (((b * p.M) + m) * planeOut) + (oy * p.Ow);
                                epilogue.Apply(output.AsSpan(at, p.Ow), at);
                            }
                        }
                    }

                    int Input(int i) => ((oy0 + (i / nvec)) * p.Sh * wq) + xs[i % nvec];

                    int Output(int i) => ((oy0 + (i / nvec)) * p.Ow) + xs[i % nvec];
                }
            }

            System.Buffers.ArrayPool<float>.Shared.Return(pad);
        });
        System.Buffers.ArrayPool<float>.Shared.Return(wpk);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    private static unsafe void Direct8x3(float* x, float* y, float* z, int* toff, int taps, float* w, float* bias, float* o, float* o1, float* o2, int plane)
    {
        Vector512<float> a00, a01, a02, a10, a11, a12, a20, a21, a22, a30, a31, a32;
        Vector512<float> a40, a41, a42, a50, a51, a52, a60, a61, a62, a70, a71, a72;
        a00 = a01 = a02 = Vector512.Create(bias[0]);
        a10 = a11 = a12 = Vector512.Create(bias[1]);
        a20 = a21 = a22 = Vector512.Create(bias[2]);
        a30 = a31 = a32 = Vector512.Create(bias[3]);
        a40 = a41 = a42 = Vector512.Create(bias[4]);
        a50 = a51 = a52 = Vector512.Create(bias[5]);
        a60 = a61 = a62 = Vector512.Create(bias[6]);
        a70 = a71 = a72 = Vector512.Create(bias[7]);
        for (int t = 0; t < taps; t++, w += 8)
        {
            int q = toff[t];
            Vector512<float> x0 = Vector512.Load(x + q), x1 = Vector512.Load(y + q), x2 = Vector512.Load(z + q);
            Vector512<float> c = Vector512.Create(w[0]);
            a00 = Vector512.FusedMultiplyAdd(x0, c, a00); a01 = Vector512.FusedMultiplyAdd(x1, c, a01); a02 = Vector512.FusedMultiplyAdd(x2, c, a02);
            c = Vector512.Create(w[1]);
            a10 = Vector512.FusedMultiplyAdd(x0, c, a10); a11 = Vector512.FusedMultiplyAdd(x1, c, a11); a12 = Vector512.FusedMultiplyAdd(x2, c, a12);
            c = Vector512.Create(w[2]);
            a20 = Vector512.FusedMultiplyAdd(x0, c, a20); a21 = Vector512.FusedMultiplyAdd(x1, c, a21); a22 = Vector512.FusedMultiplyAdd(x2, c, a22);
            c = Vector512.Create(w[3]);
            a30 = Vector512.FusedMultiplyAdd(x0, c, a30); a31 = Vector512.FusedMultiplyAdd(x1, c, a31); a32 = Vector512.FusedMultiplyAdd(x2, c, a32);
            c = Vector512.Create(w[4]);
            a40 = Vector512.FusedMultiplyAdd(x0, c, a40); a41 = Vector512.FusedMultiplyAdd(x1, c, a41); a42 = Vector512.FusedMultiplyAdd(x2, c, a42);
            c = Vector512.Create(w[5]);
            a50 = Vector512.FusedMultiplyAdd(x0, c, a50); a51 = Vector512.FusedMultiplyAdd(x1, c, a51); a52 = Vector512.FusedMultiplyAdd(x2, c, a52);
            c = Vector512.Create(w[6]);
            a60 = Vector512.FusedMultiplyAdd(x0, c, a60); a61 = Vector512.FusedMultiplyAdd(x1, c, a61); a62 = Vector512.FusedMultiplyAdd(x2, c, a62);
            c = Vector512.Create(w[7]);
            a70 = Vector512.FusedMultiplyAdd(x0, c, a70); a71 = Vector512.FusedMultiplyAdd(x1, c, a71); a72 = Vector512.FusedMultiplyAdd(x2, c, a72);
        }

        a00.Store(o); a01.Store(o1); a02.Store(o2); o += plane; o1 += plane; o2 += plane;
        a10.Store(o); a11.Store(o1); a12.Store(o2); o += plane; o1 += plane; o2 += plane;
        a20.Store(o); a21.Store(o1); a22.Store(o2); o += plane; o1 += plane; o2 += plane;
        a30.Store(o); a31.Store(o1); a32.Store(o2); o += plane; o1 += plane; o2 += plane;
        a40.Store(o); a41.Store(o1); a42.Store(o2); o += plane; o1 += plane; o2 += plane;
        a50.Store(o); a51.Store(o1); a52.Store(o2); o += plane; o1 += plane; o2 += plane;
        a60.Store(o); a61.Store(o1); a62.Store(o2); o += plane; o1 += plane; o2 += plane;
        a70.Store(o); a71.Store(o1); a72.Store(o2);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    private static unsafe void Direct8x2(float* x, float* y, int* toff, int taps, float* w, float* bias, float* o, float* o1, int plane)
    {
        Vector512<float> a00, a01, a10, a11, a20, a21, a30, a31, a40, a41, a50, a51, a60, a61, a70, a71;
        a00 = a01 = Vector512.Create(bias[0]);
        a10 = a11 = Vector512.Create(bias[1]);
        a20 = a21 = Vector512.Create(bias[2]);
        a30 = a31 = Vector512.Create(bias[3]);
        a40 = a41 = Vector512.Create(bias[4]);
        a50 = a51 = Vector512.Create(bias[5]);
        a60 = a61 = Vector512.Create(bias[6]);
        a70 = a71 = Vector512.Create(bias[7]);
        for (int t = 0; t < taps; t++, w += 8)
        {
            int q = toff[t];
            Vector512<float> x0 = Vector512.Load(x + q), x1 = Vector512.Load(y + q);
            Vector512<float> c = Vector512.Create(w[0]);
            a00 = Vector512.FusedMultiplyAdd(x0, c, a00); a01 = Vector512.FusedMultiplyAdd(x1, c, a01);
            c = Vector512.Create(w[1]);
            a10 = Vector512.FusedMultiplyAdd(x0, c, a10); a11 = Vector512.FusedMultiplyAdd(x1, c, a11);
            c = Vector512.Create(w[2]);
            a20 = Vector512.FusedMultiplyAdd(x0, c, a20); a21 = Vector512.FusedMultiplyAdd(x1, c, a21);
            c = Vector512.Create(w[3]);
            a30 = Vector512.FusedMultiplyAdd(x0, c, a30); a31 = Vector512.FusedMultiplyAdd(x1, c, a31);
            c = Vector512.Create(w[4]);
            a40 = Vector512.FusedMultiplyAdd(x0, c, a40); a41 = Vector512.FusedMultiplyAdd(x1, c, a41);
            c = Vector512.Create(w[5]);
            a50 = Vector512.FusedMultiplyAdd(x0, c, a50); a51 = Vector512.FusedMultiplyAdd(x1, c, a51);
            c = Vector512.Create(w[6]);
            a60 = Vector512.FusedMultiplyAdd(x0, c, a60); a61 = Vector512.FusedMultiplyAdd(x1, c, a61);
            c = Vector512.Create(w[7]);
            a70 = Vector512.FusedMultiplyAdd(x0, c, a70); a71 = Vector512.FusedMultiplyAdd(x1, c, a71);
        }

        a00.Store(o); a01.Store(o1); o += plane; o1 += plane;
        a10.Store(o); a11.Store(o1); o += plane; o1 += plane;
        a20.Store(o); a21.Store(o1); o += plane; o1 += plane;
        a30.Store(o); a31.Store(o1); o += plane; o1 += plane;
        a40.Store(o); a41.Store(o1); o += plane; o1 += plane;
        a50.Store(o); a51.Store(o1); o += plane; o1 += plane;
        a60.Store(o); a61.Store(o1); o += plane; o1 += plane;
        a70.Store(o); a71.Store(o1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    private static unsafe void Direct8x1(float* x, int* toff, int taps, float* w, float* bias, float* o, int plane)
    {
        Vector512<float> a0 = Vector512.Create(bias[0]), a1 = Vector512.Create(bias[1]), a2 = Vector512.Create(bias[2]), a3 = Vector512.Create(bias[3]);
        Vector512<float> a4 = Vector512.Create(bias[4]), a5 = Vector512.Create(bias[5]), a6 = Vector512.Create(bias[6]), a7 = Vector512.Create(bias[7]);
        for (int t = 0; t < taps; t++, w += 8)
        {
            Vector512<float> x0 = Vector512.Load(x + toff[t]);
            a0 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[0]), a0);
            a1 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[1]), a1);
            a2 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[2]), a2);
            a3 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[3]), a3);
            a4 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[4]), a4);
            a5 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[5]), a5);
            a6 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[6]), a6);
            a7 = Vector512.FusedMultiplyAdd(x0, Vector512.Create(w[7]), a7);
        }

        a0.Store(o); o += plane;
        a1.Store(o); o += plane;
        a2.Store(o); o += plane;
        a3.Store(o); o += plane;
        a4.Store(o); o += plane;
        a5.Store(o); o += plane;
        a6.Store(o); o += plane;
        a7.Store(o);
    }
}
