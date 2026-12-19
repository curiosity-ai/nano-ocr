using System.Buffers;
using MynaOcr.Core;

namespace MynaOcr.Onnx;

internal static partial class Operators
{
    /// <summary>
    /// Whether <paramref name="p"/> can start a <see cref="ConvChain"/> (a stem over one channel with several filters, or
    /// a depthwise convolution) or continue one (a depthwise convolution with one filter per channel).
    /// </summary>
    internal static bool ChainStage(ConvParams p, bool first) =>
        p.Cg == 1 && (p.Group == p.C && p.M == p.C || first && p.Group == 1 && p.C == 1 && p.M > 1);

    /// <summary>
    /// A chain of single-channel convolutions — the CNNs' first stage: a stem over the gray image with 16-32 filters,
    /// then one or two depthwise convolutions over its channels, each with its fused activation — computed depth-first:
    /// a band of the last stage's output rows at a time, each channel through every stage before the next channel, so
    /// the full-resolution intermediates (12-24 MB each at the detectors' 1024-pixel inputs) stay in cache instead of
    /// being written to memory and read back. A band computes the halo rows of the earlier stages it needs; rows of
    /// the overlap are computed by more than one band, from the same inputs, so they are the same values.
    /// </summary>
    /// <remarks>
    /// Every output element is the chain the unfused kernels compute (<see cref="DepthwiseRow"/>: the bias, then one
    /// fused multiply-add per tap in row-major tap order, padded taps included as <c>0·w</c>; <see cref="DirectConv"/>
    /// and <see cref="GroupedGemm"/> compute the same chain for a one-channel stem), then the activation, element-wise.
    /// So the outputs are bit-identical to the convolutions run one after another; shapes the banded path does not
    /// cover run them that way.
    /// </remarks>
    internal static Tensor ConvChain(OnnxNode node, List<Tensor?> x)
    {
        OnnxNode[] stages = node.Stages!;
        int count = stages.Length;
        Tensor input = x[0]!;
        var p = new ConvParams[count];
        var act = new Activation[count];
        bool banded = input.Rank == 4 && input.Type == ElementType.Float;
        int[] shape = input.Shape;
        for (int i = 0; i < count && banded; i++)
        {
            Tensor w = x[1 + (2 * i)]!;
            banded = w.Rank == 4 && shape[1] == w.Shape[1] * (int)stages[i].Int("group", 1);
            if (!banded)
            {
                break;
            }

            p[i] = Geometry(stages[i], shape, w.Shape);
            act[i] = ParseActivation(stages[i].Str(FusedActivation, ""));
            banded = ChainStage(p[i], i == 0) && act[i] != Activation.Sigmoid && p[i].Oh > 0 && p[i].Ow > 0;
            shape = [shape[0], p[i].M, p[i].Oh, p[i].Ow];
        }

        // Only large planes gain: a band of a small one costs more in per-row overhead and in the stem's
        // one-filter-at-a-time rows (the unfused stem tiles eight filters) than the traffic it saves, which for
        // planes of a few thousand pixels stays in cache anyway (the classifiers', the refiner's line crops:
        // measured slower, 0.83 -> 0.96 ms on orient). The detectors' 512-pixel planes are where it pays.
        banded = banded && (long)p[0].Oh * p[0].Ow >= 1 << 15;
        if (!banded)
        {
            Tensor current = input;
            for (int i = 0; i < count; i++)
            {
                Tensor next = Conv(stages[i], [current, x[1 + (2 * i)], x[2 + (2 * i)]]);
                if (!ReferenceEquals(current, input))
                {
                    current.Release();
                }

                current = next;
            }

            return current;
        }

        int n = input.Shape[0], m = p[count - 1].M;
        ConvParams last = p[count - 1];
        Tensor output = Tensor.Float([n, m, last.Oh, last.Ow]);

        // Bands of the last stage's rows: about 16 rows of the largest intermediate, so a channel's rows of every
        // stage stay in L1/L2.
        int bandRows = Math.Max(4, 16 * last.Oh / Math.Max(1, p[0].Oh));
        int bands = (last.Oh + bandRows - 1) / bandRows;
        int workers = Parallelism.Workers;
        if (n * bands < workers && bandRows > 1)
        {
            bandRows = Math.Max(1, last.Oh / Math.Max(1, workers / Math.Max(1, n)));
            bands = (last.Oh + bandRows - 1) / bandRows;
        }

        // Rows each stage computes for a band, from the last stage back: [lo, hi) of its output.
        (int Lo, int Hi)[] Need(int f0, int f1)
        {
            var need = new (int, int)[count];
            need[count - 1] = (f0, f1);
            for (int i = count - 1; i > 0; i--)
            {
                (int lo, int hi) = need[i];
                ConvParams q = p[i];
                need[i - 1] = (Math.Max(0, (lo * q.Sh) - q.Pt), Math.Min(q.H, ((hi - 1) * q.Sh) - q.Pt + ((q.Kh - 1) * q.Dh) + 1));
            }

            return need;
        }

        // Per stage: padded rows a band reads at most, the padded row width, and the tap offsets for that layout.
        var hpb = new int[count];
        var wq = new int[count];
        var taps = new int[count][];
        var rowsMax = new int[count];
        for (int b0 = 0; b0 < bands; b0++)
        {
            (int Lo, int Hi)[] need = Need(b0 * bandRows, Math.Min(last.Oh, (b0 + 1) * bandRows));
            for (int i = 0; i < count; i++)
            {
                rowsMax[i] = Math.Max(rowsMax[i], need[i].Hi - need[i].Lo);
            }
        }

        for (int i = 0; i < count; i++)
        {
            ConvParams q = p[i];
            hpb[i] = ((rowsMax[i] - 1) * q.Sh) + ((q.Kh - 1) * q.Dh) + 1;
            int wpad = ((q.Ow - 1) * q.Sw) + ((q.Kw - 1) * q.Dw) + 1;
            wq[i] = ((wpad + q.Sw - 1) / q.Sw) + 16;
            taps[i] = new int[q.Kh * q.Kw];
            for (int ky = 0, t = 0; ky < q.Kh; ky++)
            {
                for (int kx = 0; kx < q.Kw; kx++, t++)
                {
                    int col = kx * q.Dw;
                    taps[i][t] = ((col % q.Sw) * hpb[i] * wq[i]) + (ky * q.Dh * wq[i]) + (col / q.Sw);
                }
            }
        }

        float[] src = input.FloatArray, dst = output.FloatArray;
        long work = (long)n * m * last.Oh * last.Ow * 9 * count;
        Parallelism.For(n * bands, work, (j0, j1) =>
        {
            // Scratch: a padded band per stage, and every stage's rows but the last's (which go to the output).
            var pads = new float[count][];
            var rows = new float[count][];
            for (int i = 0; i < count; i++)
            {
                pads[i] = ArrayPool<float>.Shared.Rent((p[i].Sw * hpb[i] * wq[i]) + 16);
                rows[i] = ArrayPool<float>.Shared.Rent(Math.Max(1, rowsMax[i] * p[i].Ow));
            }

            for (int job = j0; job < j1; job++)
            {
                int item = job / bands, band = job % bands;
                int f0 = band * bandRows, f1 = Math.Min(last.Oh, f0 + bandRows);
                if (f0 >= f1)
                {
                    continue;
                }

                (int Lo, int Hi)[] need = Need(f0, f1);
                bool shared = p[0].C == 1;
                if (shared)
                {
                    // A one-channel stem: its padded input band serves every filter.
                    PadBand(src.AsSpan(item * p[0].H * p[0].W, p[0].H * p[0].W), 0, p[0].H, p[0], need[0].Lo, need[0].Hi, hpb[0], wq[0], pads[0]);
                }

                for (int ch = 0; ch < m; ch++)
                {
                    for (int i = 0; i < count; i++)
                    {
                        ConvParams q = p[i];
                        if (i == 0 && !shared)
                        {
                            PadBand(src.AsSpan(((item * q.C) + ch) * q.H * q.W, q.H * q.W), 0, q.H, q, need[0].Lo, need[0].Hi, hpb[0], wq[0], pads[0]);
                        }
                        else if (i > 0)
                        {
                            // The previous stage's rows [need[i-1]) are in rows[i-1].
                            PadBand(rows[i - 1].AsSpan(0, (need[i - 1].Hi - need[i - 1].Lo) * q.W), need[i - 1].Lo, need[i - 1].Hi, q, need[i].Lo, need[i].Hi, hpb[i], wq[i], pads[i]);
                        }

                        int lo = need[i].Lo, hi = need[i].Hi;
                        Span<float> outRows = i == count - 1
                            ? dst.AsSpan((((item * m) + ch) * q.Oh * q.Ow) + (lo * q.Ow), (hi - lo) * q.Ow)
                            : rows[i].AsSpan(0, (hi - lo) * q.Ow);
                        Tensor w = x[1 + (2 * i)]!;
                        Tensor? bias = x[2 + (2 * i)];
                        BandRows(pads[i], taps[i], w.FloatArray.AsSpan(ch * q.Kh * q.Kw, q.Kh * q.Kw), bias is null ? 0f : bias.FloatArray[ch], q, wq[i], hi - lo, outRows);
                        if (act[i] != Activation.None)
                        {
                            new Epilogue(null, act[i]).Apply(outRows, 0);
                        }
                    }
                }
            }

            for (int i = 0; i < count; i++)
            {
                ArrayPool<float>.Shared.Return(pads[i]);
                ArrayPool<float>.Shared.Return(rows[i]);
            }
        });
        return output;
    }

    /// <summary>
    /// The padded, phase-split rows a stage reads for output rows <c>[lo, hi)</c> — padded rows
    /// <c>[lo·Sh, (hi−1)·Sh + (Kh−1)·Dh + 1)</c>, stored from row 0 of each phase (<paramref name="hp"/> rows a phase) —
    /// from an input of which rows <c>[inLo, inHi)</c> are in <paramref name="src"/>; rows outside the input are zeros.
    /// </summary>
    private static void PadBand(ReadOnlySpan<float> src, int inLo, int inHi, ConvParams p, int lo, int hi, int hp, int wq, float[] pad)
    {
        int y0 = lo * p.Sh, y1 = ((hi - 1) * p.Sh) + ((p.Kh - 1) * p.Dh) + 1;
        for (int q = 0; q < p.Sw; q++)
        {
            for (int y = y0; y < y1; y++)
            {
                int iy = y - p.Pt;
                ReadOnlySpan<float> row = (uint)iy >= (uint)p.H ? default : src.Slice((iy - inLo) * p.W, p.W);
                PadRow(row, p, q, pad.AsSpan((q * hp * wq) + ((y - y0) * wq), wq));
            }
        }
    }

    /// <summary>Output rows of one filter over a padded band from <see cref="PadBand"/>, as <see cref="DepthwisePlane"/> computes them.</summary>
    private static unsafe void BandRows(float[] pad, int[] taps, ReadOnlySpan<float> w, float bias, ConvParams p, int wq, int rows, Span<float> dst)
    {
        fixed (float* src = pad)
        fixed (int* tp = taps)
        fixed (float* wp = w)
        fixed (float* d = dst)
        {
            for (int r = 0; r < rows; r++)
            {
                DepthwiseRow(src + (r * p.Sh * wq), tp, wp, taps.Length, bias, d + (r * p.Ow), p.Ow);
            }
        }
    }
}
