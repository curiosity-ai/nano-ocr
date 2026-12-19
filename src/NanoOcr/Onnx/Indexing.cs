using System.Numerics.Tensors;

namespace NanoOcr.Onnx;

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
        Tensor result = Tensor.Create(data.Type, (int[])indices.Shape.Clone());
        long[] idx = indices.Type == ElementType.Int64 ? indices.LongArray : indices.ToLongArray();
        if (result.Length == 0)
        {
            return result;
        }

        switch (data.Type)
        {
            case ElementType.Float: GatherElementsCore(data.FloatArray, data.Shape, idx, indices.Shape, result.FloatArray, axis); break;
            case ElementType.Int64: GatherElementsCore(data.LongArray, data.Shape, idx, indices.Shape, result.LongArray, axis); break;
            default: GatherElementsCore(data.BoolArray, data.Shape, idx, indices.Shape, result.BoolArray, axis); break;
        }

        return result;
    }

    /// <summary>
    /// The offset in data of each row's first element along the indices' last axis, the indexed axis counted as 0
    /// (rows of the indices' last axis, so the rest of the coordinate is fixed within a row).
    /// </summary>
    private static int[] RowBases(int[] dataShape, int[] shape, int axis)
    {
        int rank = shape.Length;
        int[] dataStrides = Tensor.Strides(dataShape);
        int w = shape[^1];
        int rows = w == 0 ? 0 : Tensor.SizeOf(shape) / w;
        var bases = new int[rows];
        var counter = new int[rank];
        for (int r = 0; r < rows; r++)
        {
            int b = 0;
            for (int d = 0; d < rank - 1; d++)
            {
                if (d != axis)
                {
                    b += counter[d] * dataStrides[d];
                }
            }

            bases[r] = b;
            for (int d = rank - 2; d >= 0; d--)
            {
                if (++counter[d] < shape[d])
                {
                    break;
                }

                counter[d] = 0;
            }
        }

        return bases;
    }

    private static void GatherElementsCore<T>(T[] data, int[] dataShape, long[] idx, int[] shape, T[] dst, int axis)
    {
        int rank = shape.Length;
        int dim = dataShape[axis];
        int axisStride = Tensor.Strides(dataShape)[axis];
        int lastStride = axis == rank - 1 ? 0 : 1;
        int w = shape[^1];
        int[] bases = RowBases(dataShape, shape, axis);
        Core.Parallelism.For(bases.Length, (long)bases.Length * w / 4, (r0, r1) =>
        {
            for (int r = r0; r < r1; r++)
            {
                int start = r * w, b = bases[r];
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

                    dst[start + i] = data[b + ((int)j * axisStride) + (i * lastStride)];
                }
            }
        });
    }

    /// <summary>
    /// <c>GatherElements(data, Expand(index, shape), axis)</c> in one step. When the expanded index is constant along
    /// every axis after <paramref name="axis"/> and <paramref name="data"/> matches the output on every axis but
    /// <paramref name="axis"/>, each output row (the axes after <paramref name="axis"/>) is a copy of one data row;
    /// otherwise the two operators run as written.
    /// </summary>
    internal static Tensor GatherExpanded(Tensor data, Tensor index, Tensor shapeTensor, int axis)
    {
        int[] shape = Broadcast.Shape(index.Shape, ToInts(shapeTensor));
        int rank = shape.Length;
        axis = Axis(axis, rank);
        bool rows = data.Rank == rank;
        for (int d = 0; d < rank && rows; d++)
        {
            int id = d - (rank - index.Rank);
            rows = (d == axis || data.Shape[d] == shape[d]) && (d <= axis || id < 0 || index.Shape[id] == 1);
        }

        if (!rows)
        {
            Tensor expanded = Expand(index, shapeTensor);
            Tensor gathered = GatherElements(data, expanded, axis);
            expanded.Release();
            return gathered;
        }

        int outer = 1, inner = 1;
        for (int d = 0; d < axis; d++)
        {
            outer *= shape[d];
        }

        for (int d = axis + 1; d < rank; d++)
        {
            inner *= shape[d];
        }

        int n = shape[axis], dim = data.Shape[axis];
        int[] head = shape[..(axis + 1)];
        int[] indexHead = new int[axis + 1];
        for (int d = 0; d <= axis; d++)
        {
            int id = d - (rank - index.Rank);
            indexHead[d] = id < 0 ? 1 : index.Shape[id];
        }

        // Offsets of the index over [outer, n] (its axes after `axis` are all 1, so it is laid out as indexHead).
        int[] at = Broadcast.Offsets(indexHead, head);
        long[] idx = index.Type == ElementType.Int64 ? index.LongArray : index.ToLongArray();
        Tensor result = Tensor.Create(data.Type, shape);
        Core.Parallelism.For(outer * n, (long)outer * n * inner / 4, (r0, r1) =>
        {
            for (int r = r0; r < r1; r++)
            {
                long j = idx[at[r]];
                if (j < 0)
                {
                    j += dim;
                }

                if ((ulong)j >= (ulong)dim)
                {
                    throw new IndexOutOfRangeException($"GatherElements index {idx[at[r]]} is out of range for an axis of {dim}.");
                }

                Copy(data, (int)((((long)(r / n) * dim) + j) * inner), result, r * inner, inner);
            }
        });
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
        if (indices.Length == 0)
        {
            return result;
        }

        switch (data.Type)
        {
            case ElementType.Float:
                ScatterElementsCore(result.FloatArray, data.Shape, idx, indices.Shape, updates.FloatArray, axis, reduction switch
                {
                    "add" => static (z, u) => z + u,
                    "mul" => static (z, u) => z * u,
                    "max" => static (z, u) => MathF.Max(z, u),
                    "min" => static (z, u) => MathF.Min(z, u),
                    _ => null,
                });
                break;
            case ElementType.Int64:
                ScatterElementsCore(result.LongArray, data.Shape, idx, indices.Shape, updates.LongArray, axis, reduction switch
                {
                    "add" => static (z, u) => z + u,
                    "mul" => static (z, u) => z * u,
                    "max" => static (z, u) => Math.Max(z, u),
                    "min" => static (z, u) => Math.Min(z, u),
                    _ => null,
                });
                break;
            default:
                ScatterElementsCore(result.BoolArray, data.Shape, idx, indices.Shape, updates.BoolArray, axis, reduction switch
                {
                    "add" or "max" => static (z, u) => z || u,
                    "mul" or "min" => static (z, u) => z && u,
                    _ => null,
                });
                break;
        }

        return result;
    }

    private static void ScatterElementsCore<T>(T[] dst, int[] dataShape, long[] idx, int[] shape, T[] updates, int axis, Func<T, T, T>? combine)
    {
        int rank = shape.Length;
        int dim = dataShape[axis];
        int axisStride = Tensor.Strides(dataShape)[axis];
        int lastStride = axis == rank - 1 ? 0 : 1;
        int w = shape[^1];
        int[] bases = RowBases(dataShape, shape, axis);

        // Sequential: two updates may land on one element, and their order is the result.
        for (int r = 0; r < bases.Length; r++)
        {
            int start = r * w, b = bases[r];
            for (int i = 0; i < w; i++)
            {
                long j = idx[start + i];
                if (j < 0)
                {
                    j += dim;
                }

                if ((ulong)j >= (ulong)dim)
                {
                    throw new IndexOutOfRangeException($"ScatterElements index {idx[start + i]} is out of range for an axis of {dim}.");
                }

                ref T z = ref dst[b + ((int)j * axisStride) + (i * lastStride)];
                z = combine is null ? updates[start + i] : combine(z, updates[start + i]);
            }
        }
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
