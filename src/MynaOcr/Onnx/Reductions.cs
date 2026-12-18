using System.Numerics.Tensors;

namespace MynaOcr.Onnx;

internal static partial class Operators
{
    internal enum ReduceOp { Sum, Mean, Max, Min, L2 }

    /// <summary>ONNX GlobalAveragePool: the mean of each <c>[n, c]</c> plane, as <c>[N, C, 1, …]</c>.</summary>
    internal static Tensor GlobalAveragePool(Tensor t)
    {
        int planes = t.Shape[0] * t.Shape[1];
        int size = planes == 0 ? 0 : t.Length / planes;
        int[] shape = new int[t.Rank];
        Array.Fill(shape, 1);
        shape[0] = t.Shape[0];
        shape[1] = t.Shape[1];
        Tensor result = Tensor.Float(shape);
        ReadOnlySpan<float> x = t.Floats;
        Span<float> z = result.Floats;
        for (int p = 0; p < planes; p++)
        {
            z[p] = TensorPrimitives.Sum(x.Slice(p * size, size)) / size;
        }

        return result;
    }

    internal static Tensor Reduce(OnnxNode node, List<Tensor?> x, ReduceOp op)
    {
        Tensor t = x[0]!;
        long[]? axesSpec = x.Count > 1 && x[1] is not null ? x[1]!.ToLongArray() : node.Ints("axes");
        bool keep = node.Int("keepdims", 1) != 0;
        int rank = t.Rank;
        bool[] reduce = new bool[rank];
        if (axesSpec is null || axesSpec.Length == 0)
        {
            if (node.Int("noop_with_empty_axes", 0) != 0)
            {
                return t.Reshape((int[])t.Shape.Clone());
            }

            Array.Fill(reduce, true);
        }
        else
        {
            foreach (long a in axesSpec)
            {
                reduce[Axis(a, rank)] = true;
            }
        }

        var outShape = new List<int>();
        var keptShape = new int[rank];
        for (int d = 0; d < rank; d++)
        {
            keptShape[d] = reduce[d] ? 1 : t.Shape[d];
            if (!reduce[d])
            {
                outShape.Add(t.Shape[d]);
            }
            else if (keep)
            {
                outShape.Add(1);
            }
        }

        int outLen = Tensor.SizeOf(keptShape);
        int count = outLen == 0 ? 0 : t.Length / outLen;
        if (t.Type == ElementType.Int64)
        {
            if (op == ReduceOp.L2)
            {
                throw new NotSupportedException("ReduceL2 on integers.");
            }

            Tensor ri = Tensor.Int64([.. outShape], clear: op is not (ReduceOp.Max or ReduceOp.Min));
            if (op is ReduceOp.Max or ReduceOp.Min)
            {
                ri.Longs.Fill(op == ReduceOp.Max ? long.MinValue : long.MaxValue);
            }

            int[] oi = Broadcast.Offsets(keptShape, t.Shape);
            Span<long> src = t.Longs, dst = ri.Longs;
            for (int i = 0; i < src.Length; i++)
            {
                dst[oi[i]] = op switch
                {
                    ReduceOp.Max => Math.Max(dst[oi[i]], src[i]),
                    ReduceOp.Min => Math.Min(dst[oi[i]], src[i]),
                    _ => dst[oi[i]] + src[i],
                };
            }

            if (op == ReduceOp.Mean)
            {
                for (int i = 0; i < dst.Length; i++)
                {
                    dst[i] /= Math.Max(count, 1);
                }
            }

            return ri;
        }

        Tensor result = Tensor.Float([.. outShape]);
        Span<float> output = result.Floats;

        // Common case: the reduced axes are a contiguous suffix (e.g. global pooling, last axis).
        int firstReduced = Array.IndexOf(reduce, true);
        bool suffix = firstReduced >= 0 && reduce.Skip(firstReduced).All(r => r);
        if (suffix)
        {
            float[] src = t.FloatArray, dst = result.FloatArray;
            Core.Parallelism.For(outLen, (long)t.Length, (s0, s1) =>
            {
                for (int o = s0; o < s1; o++)
                {
                    ReadOnlySpan<float> row = src.AsSpan(o * count, count);
                    dst[o] = op switch
                    {
                        ReduceOp.Max => count == 0 ? float.NegativeInfinity : TensorPrimitives.Max(row),
                        ReduceOp.Min => count == 0 ? float.PositiveInfinity : TensorPrimitives.Min(row),
                        ReduceOp.Sum => TensorPrimitives.Sum(row),
                        ReduceOp.L2 => MathF.Sqrt(TensorPrimitives.SumOfSquares(row)),
                        _ => TensorPrimitives.Sum(row) / count,
                    };
                }
            });
            return result;
        }

        // General case: walk the input as coalesced runs; within a run the output either advances with the
        // input (a kept axis innermost: an element-wise accumulate) or stays put (a reduced axis: one reduction).
        if (op is ReduceOp.Max or ReduceOp.Min)
        {
            output.Fill(op == ReduceOp.Max ? float.NegativeInfinity : float.PositiveInfinity);
        }
        else
        {
            output.Clear();
        }

        var plan = new Broadcast.RunPlanN(t.Shape, keptShape);
        int inner = plan.Inner;
        bool along = plan.Steps[0] == 1;
        float[] data = t.FloatArray, acc = result.FloatArray;
        Span<int> off = stackalloc int[1];
        for (int r = 0; r < plan.Count && t.Length > 0; r++)
        {
            plan.Offsets(r, off);
            ReadOnlySpan<float> run = data.AsSpan(r * inner, inner);
            if (along)
            {
                Span<float> dst = acc.AsSpan(off[0], inner);
                switch (op)
                {
                    case ReduceOp.Max: TensorPrimitives.Max(dst, run, dst); break;
                    case ReduceOp.Min: TensorPrimitives.Min(dst, run, dst); break;
                    case ReduceOp.L2: TensorPrimitives.FusedMultiplyAdd(run, run, dst, dst); break;
                    default: TensorPrimitives.Add(dst, run, dst); break;
                }
            }
            else
            {
                ref float o = ref acc[off[0]];
                o = op switch
                {
                    ReduceOp.Max => MathF.Max(o, TensorPrimitives.Max(run)),
                    ReduceOp.Min => MathF.Min(o, TensorPrimitives.Min(run)),
                    ReduceOp.L2 => o + TensorPrimitives.SumOfSquares(run),
                    _ => o + TensorPrimitives.Sum(run),
                };
            }
        }

        if (op == ReduceOp.L2)
        {
            TensorPrimitives.Sqrt(output, output);
        }

        if (op == ReduceOp.Mean && count > 0)
        {
            TensorPrimitives.Multiply(output, 1f / count, output);
        }

        return result;
    }

    internal static Tensor ArgMax(Tensor t, int axis, bool keepDims, bool selectLast)
    {
        axis = Axis(axis, t.Rank);
        int outer = 1, inner = 1, dim = t.Shape[axis];
        for (int i = 0; i < axis; i++)
        {
            outer *= t.Shape[i];
        }

        for (int i = axis + 1; i < t.Rank; i++)
        {
            inner *= t.Shape[i];
        }

        var shape = new List<int>();
        for (int i = 0; i < t.Rank; i++)
        {
            if (i != axis)
            {
                shape.Add(t.Shape[i]);
            }
            else if (keepDims)
            {
                shape.Add(1);
            }
        }

        Tensor result = Tensor.Int64([.. shape]);
        float[] data = t.FloatArray;
        long[] dst = result.LongArray;
        if (inner == 1 && !selectLast)
        {
            // Rows are contiguous: TensorPrimitives finds the first maximum with SIMD.
            Core.Parallelism.For(outer, (long)outer * dim, (s0, s1) =>
            {
                for (int o = s0; o < s1; o++)
                {
                    ReadOnlySpan<float> row = data.AsSpan(o * dim, dim);
                    dst[o] = dim == 0 ? 0 : FirstMax(row);
                }
            });
            return result;
        }

        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < inner; i++)
            {
                int best = 0;
                float bestValue = data[(o * dim * inner) + i];
                for (int k = 1; k < dim; k++)
                {
                    float v = data[(((o * dim) + k) * inner) + i];
                    if (v > bestValue || (selectLast && v == bestValue))
                    {
                        bestValue = v;
                        best = k;
                    }
                }

                dst[(o * inner) + i] = best;
            }
        }

        return result;
    }

    /// <summary>The first index of the largest value (numpy's argmax; a NaN wins).</summary>
    private static int FirstMax(ReadOnlySpan<float> row)
    {
        int nan = row.IndexOf(float.NaN);
        return nan >= 0 ? nan : TensorPrimitives.IndexOfMax(row);
    }

    internal static Tensor Softmax(Tensor t, int axis)
    {
        axis = Axis(axis, t.Rank);
        Tensor result = Tensor.Float((int[])t.Shape.Clone());
        int dim = t.Shape[axis];
        int inner = 1;
        for (int i = axis + 1; i < t.Rank; i++)
        {
            inner *= t.Shape[i];
        }

        int outer = dim == 0 ? 0 : t.Length / (dim * inner);
        float[] src = t.FloatArray, dst = result.FloatArray;
        if (inner == 1)
        {
            Core.Parallelism.For(outer, (long)t.Length * 4, (s, e) =>
            {
                for (int o = s; o < e; o++)
                {
                    SoftmaxRow(src.AsSpan(o * dim, dim), dst.AsSpan(o * dim, dim));
                }
            });
            return result;
        }

        var row = new float[dim];
        var outRow = new float[dim];
        for (int o = 0; o < outer; o++)
        {
            for (int i = 0; i < inner; i++)
            {
                for (int k = 0; k < dim; k++)
                {
                    row[k] = src[(((o * dim) + k) * inner) + i];
                }

                SoftmaxRow(row, outRow);
                for (int k = 0; k < dim; k++)
                {
                    dst[(((o * dim) + k) * inner) + i] = outRow[k];
                }
            }
        }

        return result;
    }

    /// <summary>Softmax of one row: subtract the maximum, exponentiate, divide by the sum.</summary>
    internal static void SoftmaxRow(ReadOnlySpan<float> x, Span<float> z)
    {
        if (x.Length == 0)
        {
            return;
        }

        float max = TensorPrimitives.Max(x);
        if (float.IsNegativeInfinity(max))
        {
            z.Fill(float.NaN);
            return;
        }

        TensorPrimitives.Subtract(x, max, z);
        TensorPrimitives.Exp(z, z);
        float sum = TensorPrimitives.Sum(z);
        TensorPrimitives.Divide(z, sum, z);
    }
}
