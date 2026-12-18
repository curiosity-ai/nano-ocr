using System.Buffers;
using System.Numerics.Tensors;
using MynaOcr.Core;

namespace MynaOcr.Onnx;

internal static partial class Operators
{
    /// <summary>
    /// ONNX Runtime's contrib <c>com.microsoft.Attention</c> (CPU: <c>attention.cc</c>, <c>attention_cpu_base.h</c>),
    /// the case the recognizers export: <c>input [B, S, D]</c>, packed <c>weights [D, 3·hidden]</c> (query, key and
    /// value column blocks, each split into <c>num_heads</c> heads of <c>hidden / num_heads</c>), <c>bias [3·hidden]</c>
    /// and an optional <c>mask_index</c>; no past state, no attention bias, not unidirectional.
    /// Per batch item and head: <c>P = softmax(scale · Q·Kᵀ + mask)</c>, <c>out = P·V</c>, heads concatenated to
    /// <c>[B, S, hidden]</c>. <c>scale</c> defaults to <c>1/√head_size</c>. The mask follows <c>PrepareMask</c>:
    /// a key position whose mask is 0 adds <c>mask_filter_value</c> to the score (raw masks <c>[B, T]</c> and
    /// <c>[B, S, T]</c>); a 1-D mask <c>[B]</c> holds each item's valid key length (right padding), <c>[2B]</c> its
    /// end then start.
    /// </summary>
    internal static Tensor Attention(OnnxNode node, List<Tensor?> x)
    {
        Tensor input = x[0]!, weights = x[1]!;
        Tensor? bias = x.Count > 2 ? x[2] : null;
        Tensor? mask = x.Count > 3 ? x[3] : null;
        if (x.Count > 4 && x.Skip(4).Any(t => t is not null))
        {
            throw new NotSupportedException("Attention with past state or attention bias.");
        }

        if (node.Int("unidirectional", 0) != 0 || node.Attributes.ContainsKey("qkv_hidden_sizes") && node.Ints("qkv_hidden_sizes") is { Length: > 0 } q && q.Distinct().Count() > 1)
        {
            throw new NotSupportedException("Attention: unidirectional or unequal qkv_hidden_sizes.");
        }

        int heads = (int)node.Int("num_heads", 1);
        float filter = node.Float("mask_filter_value", -10000f);
        int b = input.Shape[0], s = input.Shape[1], d = input.Shape[2];
        int hidden3 = weights.Shape[1];
        int hidden = hidden3 / 3;
        int hs = hidden / heads;
        float scale = node.Float("scale", 0f) is var sc && sc != 0f ? sc : 1f / MathF.Sqrt(hs);

        // Q, K and V for every token in one product: [B·S, 3·hidden], bias first, as ORT accumulates onto it.
        int tokens = b * s;
        float[] qkv = ArrayPool<float>.Shared.Rent(Math.Max(1, tokens * hidden3));
        if (bias is not null)
        {
            ReadOnlySpan<float> bv = bias.Floats;
            for (int t = 0; t < tokens; t++)
            {
                bv.CopyTo(qkv.AsSpan(t * hidden3, hidden3));
            }
        }

        Gemm.Multiply(tokens, hidden3, d, input.Floats, d, weights.Floats, hidden3, qkv, hidden3, accumulate: bias is not null);

        // The additive mask, one row of T per (item, query) — or per item when it does not vary by query.
        float[]? additive = null;
        bool perQuery = false;
        if (mask is not null)
        {
            long[] m = mask.ToLongArray();
            if (mask.Rank == 2 && mask.Shape[0] == b && mask.Shape[1] == s)
            {
                additive = new float[b * s];
                for (int i = 0; i < m.Length; i++)
                {
                    additive[i] = m[i] > 0 ? 0f : filter;
                }
            }
            else if (mask.Rank == 3 && mask.Shape[0] == b && mask.Shape[1] == s && mask.Shape[2] == s)
            {
                perQuery = true;
                additive = new float[b * s * s];
                for (int i = 0; i < m.Length; i++)
                {
                    additive[i] = m[i] > 0 ? 0f : filter;
                }
            }
            else if (mask.Rank == 1 && (mask.Shape[0] == b || mask.Shape[0] == 2 * b))
            {
                additive = new float[b * s];
                for (int i = 0; i < b; i++)
                {
                    long end = m[i], start = mask.Shape[0] == 2 * b ? m[b + i] : 0;
                    for (int j = 0; j < s; j++)
                    {
                        additive[(i * s) + j] = j >= start && j < end ? 0f : filter;
                    }
                }
            }
            else
            {
                throw new NotSupportedException($"Attention mask_index of shape [{string.Join(",", mask.Shape)}].");
            }
        }

        Tensor result = Tensor.Float([b, s, hidden]);
        float[] output = result.FloatArray;
        int jobs = b * heads;
        Parallelism.For(jobs, (long)jobs * s * s * hs * 2, (j0, j1) => AttendHeads(j0, j1, qkv, output, additive, perQuery, s, heads, hs, hidden, scale));
        ArrayPool<float>.Shared.Return(qkv);
        return result;
    }

    /// <summary>Heads <c>[j0, j1)</c> (job = item · heads + head) of <see cref="Attention"/>, single-threaded each.</summary>
    private static void AttendHeads(int j0, int j1, float[] qkv, float[] output, float[]? additive, bool perQuery, int s, int heads, int hs, int hidden, float scale)
    {
        int hidden3 = 3 * hidden;
        float[] kt = ArrayPool<float>.Shared.Rent(hs * s);
        float[] scores = ArrayPool<float>.Shared.Rent(s * s);
        using (Parallelism.Use(1))
        {
            for (int job = j0; job < j1; job++)
            {
                int item = job / heads, head = job % heads;
                int rowBase = item * s * hidden3;
                int qOff = rowBase + (head * hs), kOff = rowBase + hidden + (head * hs), vOff = rowBase + (2 * hidden) + (head * hs);

                // Kᵀ [hs, S], so the score product reads both operands row-major.
                for (int t = 0; t < s; t++)
                {
                    ReadOnlySpan<float> krow = qkv.AsSpan(kOff + (t * hidden3), hs);
                    for (int c = 0; c < hs; c++)
                    {
                        kt[(c * s) + t] = krow[c];
                    }
                }

                Gemm.Multiply(s, s, hs, qkv.AsSpan(qOff), hidden3, kt, s, scores, s);
                for (int i = 0; i < s; i++)
                {
                    Span<float> row = scores.AsSpan(i * s, s);
                    TensorPrimitives.Multiply(row, scale, row);
                    if (additive is not null)
                    {
                        TensorPrimitives.Add(row, additive.AsSpan(perQuery ? ((item * s) + i) * s : item * s, s), row);
                    }

                    SoftmaxRow(row, row);
                }

                // P·V straight into the head's columns of [B, S, hidden].
                Gemm.Multiply(s, hs, s, scores, s, qkv.AsSpan(vOff), hidden3, output.AsSpan((item * s * hidden) + (head * hs)), hidden);
            }
        }

        ArrayPool<float>.Shared.Return(kt);
        ArrayPool<float>.Shared.Return(scores);
    }
}
