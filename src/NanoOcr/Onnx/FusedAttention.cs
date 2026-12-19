using System.Buffers;
using System.Numerics.Tensors;
using NanoOcr.Core;

namespace NanoOcr.Onnx;

internal static partial class Operators
{
    /// <summary>The attribute <c>MatMulSoftmax</c> carries for the scalar step between the score product and the softmax.</summary>
    internal const string FusedScaleOp = "nanoocr.scale_op";

    /// <summary>
    /// <c>MatMul(Softmax(Where(mask, f, MatMul(a, b) [÷ or × s])), v)</c> (the scale and the mask optional) — scaled dot-product attention as the graph models and the
    /// math encoder export it — computed a block of query rows at a time, so the <c>[…, N, M]</c> score and probability
    /// tensors (3.7 MB a head at the math encoder's 960 tokens) never leave the cache. Each step is the operation the
    /// unfused nodes perform, on the same values: the score block is <see cref="MatMul"/>'s product restricted to those
    /// rows (every output is the same in-order FMA chain over <c>k</c> whatever rows a product covers), the scalar step
    /// is one correctly rounded division or multiplication, the softmax is <see cref="SoftmaxRow"/>, and the second
    /// product is again the same chains. So the result is bit-identical to the four nodes it replaces. Shapes outside
    /// what the blocked path covers (broadcast batch dimensions, a softmax over another axis) run the four operators
    /// in sequence.
    /// </summary>
    internal static Tensor MatMulSoftmax(Tensor a, Tensor b, Tensor v, Tensor? s, string scaleOp, int axis, Tensor? cond = null, Tensor? fill = null)
    {
        int rank = a.Rank;
        int[] scoreShape = (int[])a.Shape.Clone();
        scoreShape[^1] = b.Shape[^1];
        bool blocked = a.Type == ElementType.Float && b.Type == ElementType.Float && v.Type == ElementType.Float
            && rank >= 2 && b.Rank == rank && v.Rank == rank && (s is null || s.Type == ElementType.Float && s.Length == 1 && s.Rank <= rank)
            && (axis == -1 || axis == rank - 1)
            && a.Shape.AsSpan(0, rank - 2).SequenceEqual(b.Shape.AsSpan(0, rank - 2))
            && a.Shape.AsSpan(0, rank - 2).SequenceEqual(v.Shape.AsSpan(0, rank - 2))
            && b.Shape[^2] == a.Shape[^1] && v.Shape[^2] == b.Shape[^1]
            && a.Length > 0 && b.Length > 0 && v.Length > 0
            && (cond is null || cond.Type == ElementType.Bool && fill is { Type: ElementType.Float, Length: 1 } && fill.Rank <= rank
                && cond.Rank <= rank && Broadcast.Shape(cond.Shape, scoreShape).AsSpan().SequenceEqual(scoreShape));
        if (!blocked)
        {
            Tensor scores = MatMul(a, b);
            if (s is not null)
            {
                Tensor scaled = Binary(scores, s, scaleOp == "Mul" ? BinaryOp.Mul : BinaryOp.Div);
                scores.Release();
                scores = scaled;
            }

            if (cond is not null)
            {
                Tensor masked = Where(cond, fill!, scores);
                scores.Release();
                scores = masked;
            }

            Tensor probs = Softmax(scores, axis);
            scores.Release();
            Tensor result = MatMul(probs, v);
            probs.Release();
            return result;
        }

        int n = a.Shape[^2], k = a.Shape[^1], m = b.Shape[^1], dv = v.Shape[^1];
        int count = a.Length / (n * k);
        int[] shape = (int[])a.Shape.Clone();
        shape[^1] = dv;
        Tensor output = Tensor.Float(shape);
        float[] x = a.FloatArray, y = b.FloatArray, w = v.FloatArray, z = output.FloatArray;
        float scalar = s is null ? 0f : s.Floats[0];
        bool divide = s is not null && scaleOp != "Mul", multiply = s is not null && scaleOp == "Mul";

        // The mask's strides against the scores [batch..., n, m] (0 along broadcast axes).
        int[]? cstr = cond is null ? null : Broadcast.Strides(cond.Shape, scoreShape);
        bool[]? cb = cond?.BoolArray;
        float fv = fill is null ? 0f : fill.Floats[0];

        // Rows per block: the block's scores stay within ~128 KB.
        int rows = Math.Clamp(32768 / m / 8 * 8, 8, 64);
        int blocks = (n + rows - 1) / rows;
        long work = (long)count * n * m * (k + dv);
        Parallelism.For(count * blocks, work, (j0, j1) =>
        {
            float[] scores = ArrayPool<float>.Shared.Rent(rows * m);
            for (int job = j0; job < j1; job++)
            {
                int item = job / blocks, r0 = job % blocks * rows, r = Math.Min(rows, n - r0);
                GemmSerial.Multiply(r, m, k, x.AsSpan(((item * n) + r0) * k), k, y.AsSpan(item * k * m), m, scores, m);
                Span<float> block = scores.AsSpan(0, r * m);
                if (divide)
                {
                    TensorPrimitives.Divide(block, scalar, block);
                }
                else if (multiply)
                {
                    TensorPrimitives.Multiply(block, scalar, block);
                }

                if (cb is not null)
                {
                    // Where(cond, fill, scores): a selection, no arithmetic.
                    int baseOff = 0;
                    for (int d = rank - 3, rest = item; d >= 0; d--)
                    {
                        baseOff += rest % scoreShape[d] * cstr![d];
                        rest /= scoreShape[d];
                    }

                    int cs = cstr![rank - 1];
                    for (int i = 0; i < r; i++)
                    {
                        int off = baseOff + ((r0 + i) * cstr[rank - 2]);
                        Span<float> row = scores.AsSpan(i * m, m);
                        for (int j = 0; j < m; j++)
                        {
                            if (cb[off + (j * cs)])
                            {
                                row[j] = fv;
                            }
                        }
                    }
                }

                for (int i = 0; i < r; i++)
                {
                    SoftmaxRow(scores.AsSpan(i * m, m), scores.AsSpan(i * m, m));
                }

                GemmSerial.Multiply(r, dv, m, scores, m, w.AsSpan(item * m * dv), dv, z.AsSpan(((item * n) + r0) * dv), dv);
            }

            ArrayPool<float>.Shared.Return(scores);
        });
        return output;
    }
}
