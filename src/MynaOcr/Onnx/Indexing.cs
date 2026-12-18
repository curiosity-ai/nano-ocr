using System.Numerics.Tensors;

namespace MynaOcr.Onnx;

/// <summary>Index-driven operators: <c>NonZero</c>, <c>Pad</c>, <c>GatherElements</c>, <c>ScatterElements</c>, <c>TopK</c>.</summary>
internal static partial class Operators
{
    /// <summary>ONNX NonZero: the coordinates of every nonzero element, <c>[rank, count]</c>, in row-major order.</summary>
    internal static Tensor NonZero(Tensor x)
    {
        int rank = Math.Max(1, x.Rank);
        int[] shape = x.Rank == 0 ? [1] : x.Shape;
        int n = x.Length;
        var hits = new List<int>();
        switch (x.Type)
        {
            case ElementType.Float:
                {
                    ReadOnlySpan<float> v = x.Floats;
                    for (int i = 0; i < n; i++) { if (v[i] != 0) hits.Add(i); }
                    break;
                }

            case ElementType.Int64:
                {
                    ReadOnlySpan<long> v = x.Longs;
                    for (int i = 0; i < n; i++) { if (v[i] != 0) hits.Add(i); }
                    break;
                }

            default:
                {
                    ReadOnlySpan<bool> v = x.Bools;
                    for (int i = 0; i < n; i++) { if (v[i]) hits.Add(i); }
                    break;
                }
        }

        int count = hits.Count;
        Tensor result = Tensor.Int64([rank, count]);
        Span<long> z = result.Longs;
        int[] strides = Tensor.Strides(shape);
        for (int j = 0; j < count; j++)
        {
            int flat = hits[j];
            for (int d = 0; d < rank; d++)
            {
                z[(d * count) + j] = flat / strides[d];
                flat %= strides[d];
            }
        }

        return result;
    }

    /// <summary>
    /// ONNX Pad (opset 11+, <c>constant</c>, <c>edge</c> and <c>reflect</c> modes): <c>pads</c> is
    /// <c>[begin_0 … begin_r, end_0 … end_r]</c> over <c>axes</c> (all by default); a negative pad crops.
    /// </summary>
    internal static Tensor Pad(OnnxNode node, List<Tensor?> x)
    {
        Tensor data = x[0]!;
        int rank = data.Rank;
        long[] raw = x.Count > 1 && x[1] is not null ? x[1]!.ToLongArray() : node.Ints("pads") ?? [];
        Tensor? value = x.Count > 2 ? x[2] : null;
        int[] axes = x.Count > 3 && x[3] is not null
            ? x[3]!.ToLongArray().Select(a => Axis(a, rank)).ToArray()
            : Enumerable.Range(0, rank).ToArray();
        string mode = node.Str("mode", "constant");
        var begin = new int[rank];
        var end = new int[rank];
        for (int i = 0; i < axes.Length; i++)
        {
            begin[axes[i]] = (int)raw[i];
            end[axes[i]] = (int)raw[i + axes.Length];
        }

        var shape = new int[rank];
        for (int d = 0; d < rank; d++)
        {
            shape[d] = data.Shape[d] + begin[d] + end[d];
        }

        Tensor result = Tensor.Create(data.Type, shape);
        switch (data.Type)
        {
            case ElementType.Float:
                PadCore(data.Floats, data.Shape, result.Floats, shape, begin, value is null ? 0f : value.Floats[0], mode);
                break;
            case ElementType.Int64:
                PadCore(data.Longs, data.Shape, result.Longs, shape, begin, value is null ? 0L : value.Longs[0], mode);
                break;
            default:
                PadCore(data.Bools, data.Shape, result.Bools, shape, begin, value is not null && value.Bools[0], mode);
                break;
        }

        return result;
    }

    private static void PadCore<T>(ReadOnlySpan<T> src, int[] inShape, Span<T> dst, int[] outShape, int[] begin, T fill, string mode)
    {
        int rank = outShape.Length;
        if (dst.Length == 0)
        {
            return;
        }

        if (rank == 0)
        {
            dst[0] = src[0];
            return;
        }

        int[] inStrides = Tensor.Strides(inShape);
        int w = outShape[^1], iw = inShape[^1], b = begin[^1];
        int rows = dst.Length / w;
        var counter = new int[rank - 1];
        for (int r = 0; r < rows; r++)
        {
            // Map the outer coordinates to an input row (or to none: a fill row in constant mode).
            int offset = 0;
            bool inside = true;
            for (int d = 0; d < rank - 1; d++)
            {
                int c = counter[d] - begin[d];
                if (c < 0 || c >= inShape[d])
                {
                    if (mode == "constant" || inShape[d] == 0)
                    {
                        inside = false;
                        break;
                    }

                    c = mode == "edge" ? Math.Clamp(c, 0, inShape[d] - 1) : Reflect(c, inShape[d]);
                }

                offset += c * inStrides[d];
            }

            Span<T> row = dst.Slice(r * w, w);
            if (!inside)
            {
                row.Fill(fill);
            }
            else
            {
                for (int i = 0; i < w; i++)
                {
                    int c = i - b;
                    if (c >= 0 && c < iw)
                    {
                        // The in-range stretch in one copy.
                        int len = Math.Min(iw - c, w - i);
                        src.Slice(offset + c, len).CopyTo(row.Slice(i, len));
                        i += len - 1;
                        continue;
                    }

                    row[i] = mode == "constant" || iw == 0 ? fill
                        : src[offset + (mode == "edge" ? Math.Clamp(c, 0, iw - 1) : Reflect(c, iw))];
                }
            }

            for (int d = rank - 2; d >= 0; d--)
            {
                if (++counter[d] < outShape[d])
                {
                    break;
                }

                counter[d] = 0;
            }
        }
    }

    private static int Reflect(int c, int n)
    {
        if (n == 1)
        {
            return 0;
        }

        int period = 2 * (n - 1);
        c = ((c % period) + period) % period;
        return c < n ? c : period - c;
    }

    /// <summary>
    /// ONNX GatherElements: <c>out[i₀…iₖ] = data[i₀ … index[i₀…iₖ] (at axis) … iₖ]</c>; the output has the
    /// indices' shape, and a negative index counts from the end of the axis.
    /// </summary>
    internal static Tensor GatherElements(Tensor data, Tensor indices, int axis)
    {
        axis = Axis(axis, data.Rank);
        int[] shape = (int[])indices.Shape.Clone();
        Tensor result = Tensor.Create(data.Type, shape);
        long[] idx = indices.Type == ElementType.Int64 ? indices.LongArray : indices.ToLongArray();
        int[] dataStrides = Tensor.Strides(data.Shape);
        int dim = data.Shape[axis];
        int n = result.Length;
        if (n == 0)
        {
            return result;
        }

        // Rows along the last axis of the indices: the offset of the rest is fixed within a row.
        int rank = shape.Length;
        int w = shape[^1];
        int rows = n / w;
        var counter = new int[rank];
        for (int r = 0; r < rows; r++)
        {
            int baseOffset = 0;
            for (int d = 0; d < rank - 1; d++)
            {
                if (d != axis)
                {
                    baseOffset += counter[d] * dataStrides[d];
                }
            }

            int start = r * w;
            for (int i = 0; i < w; i++)
            {
                long j = idx[start + i];
                if (j < 0)
                {
                    j += dim;
                }

                if ((ulong)j >= (ulong)dim)
                {
                    throw new IndexOutOfRangeException($"GatherElements index {idx[start + i]} is out of range for an axis of {dim}.");
                }

                int offset = baseOffset + ((int)j * dataStrides[axis]);
                if (axis != rank - 1)
                {
                    offset += i * dataStrides[rank - 1];
                }

                switch (data.Type)
                {
                    case ElementType.Float: result.FloatArray[start + i] = data.FloatArray[offset]; break;
                    case ElementType.Int64: result.LongArray[start + i] = data.LongArray[offset]; break;
                    default: result.BoolArray[start + i] = data.BoolArray[offset]; break;
                }
            }

            for (int d = rank - 2; d >= 0; d--)
            {
                if (++counter[d] < shape[d])
                {
                    break;
                }

                counter[d] = 0;
            }
        }

        return result;
    }

    /// <summary>
    /// ONNX ScatterElements: a copy of <c>data</c> with <c>updates</c> written (or, with a reduction, combined)
    /// at the positions <c>indices</c> names along <c>axis</c>, in the indices' row-major order — the order
    /// ONNX Runtime applies them in, which decides float sums under <c>reduction="add"</c>.
    /// </summary>
    internal static Tensor ScatterElements(Tensor data, Tensor indices, Tensor updates, int axis, string reduction)
    {
        axis = Axis(axis, data.Rank);
        Tensor result = Tensor.Create(data.Type, (int[])data.Shape.Clone());
        Copy(data, 0, result, 0, data.Length);
        long[] idx = indices.Type == ElementType.Int64 ? indices.LongArray : indices.ToLongArray();
        int[] dataStrides = Tensor.Strides(data.Shape);
        int[] shape = indices.Shape;
        int rank = shape.Length;
        int dim = data.Shape[axis];
        int n = indices.Length;
        var counter = new int[rank];
        for (int i = 0; i < n; i++)
        {
            long j = idx[i];
            if (j < 0)
            {
                j += dim;
            }

            if ((ulong)j >= (ulong)dim)
            {
                throw new IndexOutOfRangeException($"ScatterElements index {idx[i]} is out of range for an axis of {dim}.");
            }

            int offset = 0;
            for (int d = 0; d < rank; d++)
            {
                offset += (d == axis ? (int)j : counter[d]) * dataStrides[d];
            }

            switch (data.Type)
            {
                case ElementType.Float:
                    {
                        ref float z = ref result.FloatArray[offset];
                        float u = updates.FloatArray[i];
                        z = reduction switch { "add" => z + u, "mul" => z * u, "max" => MathF.Max(z, u), "min" => MathF.Min(z, u), _ => u };
                        break;
                    }

                case ElementType.Int64:
                    {
                        ref long z = ref result.LongArray[offset];
                        long u = updates.LongArray[i];
                        z = reduction switch { "add" => z + u, "mul" => z * u, "max" => Math.Max(z, u), "min" => Math.Min(z, u), _ => u };
                        break;
                    }

                default:
                    {
                        ref bool z = ref result.BoolArray[offset];
                        bool u = updates.BoolArray[i];
                        z = reduction switch { "add" or "max" => z || u, "mul" or "min" => z && u, _ => u };
                        break;
                    }
            }

            for (int d = rank - 1; d >= 0; d--)
            {
                if (++counter[d] < shape[d])
                {
                    break;
                }

                counter[d] = 0;
            }
        }

        return result;
    }

    /// <summary>
    /// ONNX TopK: the <c>k</c> largest (or smallest) values along <c>axis</c> and their indices. Ties go to
    /// the lower index, as ONNX Runtime's comparators (<c>GreaterValueCmp</c> / <c>LesserValueCmp</c>) order
    /// them; the result is always sorted.
    /// </summary>
    internal static Tensor[] TopK(OnnxNode node, List<Tensor?> x)
    {
        Tensor t = x[0]!;
        int k = (int)x[1]!.ToLongArray()[0];
        int axis = Axis(node.Int("axis", -1), t.Rank);
        bool largest = node.Int("largest", 1) != 0;
        int dim = t.Shape[axis];
        if (k < 0 || k > dim)
        {
            throw new InvalidOperationException($"TopK k={k} for an axis of {dim}.");
        }

        int inner = 1;
        for (int d = axis + 1; d < t.Rank; d++)
        {
            inner *= t.Shape[d];
        }

        int outer = dim == 0 ? 0 : t.Length / (dim * inner);
        int[] shape = (int[])t.Shape.Clone();
        shape[axis] = k;
        Tensor values = Tensor.Create(t.Type, shape);
        Tensor indices = Tensor.Int64((int[])shape.Clone());
        if (k == 0 || outer == 0)
        {
            return [values, indices];
        }

        float[] src = t.Type == ElementType.Float ? t.FloatArray : t.ToFloatArray();
        bool integral = t.Type == ElementType.Int64;
        long[]? isrc = integral ? t.LongArray : null;
        float[] vals = integral ? new float[values.Length] : values.FloatArray;
        long[] idx = indices.LongArray;
        int rows = outer * inner;
        Core.Parallelism.For(rows, (long)rows * dim, (r0, r1) =>
        {
            float[] row = inner == 1 ? [] : new float[dim];
            var bufV = new float[k];
            var bufI = new int[k];
            for (int r = r0; r < r1; r++)
            {
                int o = r / inner, i = r % inner;
                ReadOnlySpan<float> line;
                if (inner == 1)
                {
                    line = src.AsSpan(o * dim, dim);
                }
                else
                {
                    for (int j = 0; j < dim; j++)
                    {
                        row[j] = src[(((o * dim) + j) * inner) + i];
                    }

                    line = row;
                }

                SelectTop(line, k, largest, bufV, bufI);
                for (int j = 0; j < k; j++)
                {
                    int at = (((o * k) + j) * inner) + i;
                    vals[at] = bufV[j];
                    idx[at] = bufI[j];
                }
            }
        });

        if (integral)
        {
            // Integer data: the floats only ranked them; copy the exact values by index.
            long[] dst = values.LongArray;
            for (int r = 0; r < rows; r++)
            {
                int o = r / inner, i = r % inner;
                for (int j = 0; j < k; j++)
                {
                    int at = (((o * k) + j) * inner) + i;
                    dst[at] = isrc![(((o * dim) + (int)idx[at]) * inner) + i];
                }
            }
        }

        return [values, indices];
    }

    /// <summary>
    /// The <paramref name="k"/> best of <paramref name="line"/> in order, ties to the lower index. Scanning in
    /// index order, a value equal to one already kept never displaces it, so an insertion sort over a running
    /// top-k gives exactly the comparator's order. Large <paramref name="k"/> sorts index pairs instead.
    /// </summary>
    private static void SelectTop(ReadOnlySpan<float> line, int k, bool largest, float[] bufV, int[] bufI)
    {
        int n = line.Length;
        if (k > 32)
        {
            int[] order = new int[n];
            for (int j = 0; j < n; j++)
            {
                order[j] = j;
            }

            float[] keys = line.ToArray();
            Array.Sort(order, (p, q) =>
            {
                float a = keys[p], b = keys[q];
                if (a != b)
                {
                    return largest ? (a > b ? -1 : 1) : (a < b ? -1 : 1);
                }

                return p.CompareTo(q);
            });
            for (int j = 0; j < k; j++)
            {
                bufI[j] = order[j];
                bufV[j] = keys[order[j]];
            }

            return;
        }

        int count = 0;
        for (int j = 0; j < n; j++)
        {
            float v = line[j];
            if (count == k && !(largest ? v > bufV[k - 1] : v < bufV[k - 1]))
            {
                continue;
            }

            // Insert after every kept value that is at least as good (earlier index wins a tie).
            int pos = count == k ? k - 1 : count;
            while (pos > 0 && (largest ? v > bufV[pos - 1] : v < bufV[pos - 1]))
            {
                if (pos < k)
                {
                    bufV[pos] = bufV[pos - 1];
                    bufI[pos] = bufI[pos - 1];
                }

                pos--;
            }

            bufV[pos] = v;
            bufI[pos] = j;
            if (count < k)
            {
                count++;
            }
        }
    }
}
