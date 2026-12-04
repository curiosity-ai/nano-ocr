using System.Buffers;

namespace NanoOcr.Quantized;

/// <summary>
/// A runtime tensor of a quantized graph. Four-dimensional NCHW tensors (and three-dimensional
/// NCL ones, as N·C·1·L) are stored channels-last, <c>[N, H, W, C]</c>, which is what the integer
/// kernels want; other tensors are row-major (<see cref="ChannelsLast"/> false, dims in
/// <see cref="Shape"/>). Bytes are uint8 activations with <see cref="Scale"/> and
/// <see cref="Zero"/>; floats are plain values. Buffers come from <see cref="ArrayPool{T}.Shared"/>
/// and are longer than the data.
/// </summary>
public sealed class QValue
{
    internal QValue(int[] shape, bool channelsLast, bool bytes)
    {
        Shape = shape;
        ChannelsLast = channelsLast;
        Length = Onnx.Tensor.SizeOf(shape);
        if (bytes)
        {
            U8 = ArrayPool<byte>.Shared.Rent(Math.Max(1, Length));
        }
        else
        {
            F = ArrayPool<float>.Shared.Rent(Math.Max(1, Length));
        }
    }

    /// <summary>The logical (ONNX) shape: NCHW, NCL, or row-major dims.</summary>
    public int[] Shape { get; }

    /// <summary>Whether the data is stored <c>[N, H, W, C]</c> (rank 4) or <c>[N, L, C]</c> (rank 3).</summary>
    public bool ChannelsLast { get; }

    /// <summary>Element count.</summary>
    public int Length { get; }

    /// <summary>uint8 data, or <see langword="null"/>.</summary>
    public byte[]? U8 { get; private set; }

    /// <summary>float data, or <see langword="null"/>.</summary>
    public float[]? F { get; private set; }

    /// <summary>Quantization scale of <see cref="U8"/>.</summary>
    public float Scale { get; internal set; }

    /// <summary>Quantization zero point of <see cref="U8"/>.</summary>
    public int Zero { get; internal set; }

    /// <summary>Batch.</summary>
    public int N => Shape[0];

    /// <summary>Channels (channels-last tensors).</summary>
    public int C => Shape[1];

    /// <summary>Height (1 for NCL tensors).</summary>
    public int H => Shape.Length == 4 ? Shape[2] : 1;

    /// <summary>Width (L for NCL tensors).</summary>
    public int W => Shape.Length == 4 ? Shape[3] : Shape[2];

    /// <summary>Pixels per image (H·W).</summary>
    public int Pixels => H * W;

    internal int References;

    /// <summary>Whether a graph output holds it (never returned to the pool by the session).</summary>
    internal bool Kept;

    internal static QValue Bytes(int[] shape, bool channelsLast, float scale, int zero) =>
        new(shape, channelsLast, true) { Scale = scale, Zero = zero };

    internal static QValue Floats(int[] shape, bool channelsLast) => new(shape, channelsLast, false);

    /// <summary>A view of the same buffer with another logical shape/layout (no copy).</summary>
    internal QValue Alias(int[] shape, bool channelsLast)
    {
        var v = new QValue(shape, channelsLast, this);
        return v;
    }

    private QValue(int[] shape, bool channelsLast, QValue owner)
    {
        Shape = shape;
        ChannelsLast = channelsLast;
        Length = owner.Length;
        U8 = owner.U8;
        F = owner.F;
        Scale = owner.Scale;
        Zero = owner.Zero;
        _owner = owner;
    }

    private readonly QValue? _owner;

    /// <summary>Returns the buffer to the pool (an alias never does: the session keeps its owner alive as long).</summary>
    internal void Release()
    {
        if (_owner is not null || Kept)
        {
            return;
        }

        if (U8 is not null)
        {
            ArrayPool<byte>.Shared.Return(U8);
        }

        if (F is not null)
        {
            ArrayPool<float>.Shared.Return(F);
        }

        U8 = null;
        F = null;
    }

    /// <summary>The values as floats in logical (NCHW / row-major) order; bytes are dequantized.</summary>
    public float[] ToLogicalFloats()
    {
        var o = new float[Length];
        for (int i = 0; i < Length; i++)
        {
            int src = ChannelsLast ? PhysicalIndex(i) : i;
            o[i] = U8 is not null ? (U8[src] - Zero) * Scale : F![src];
        }

        return o;
    }

    /// <summary>The bytes in logical order (uint8 tensors only).</summary>
    public byte[] ToLogicalBytes()
    {
        var o = new byte[Length];
        for (int i = 0; i < Length; i++)
        {
            o[i] = U8![ChannelsLast ? PhysicalIndex(i) : i];
        }

        return o;
    }

    /// <summary>Channels-last index of logical element <paramref name="i"/>.</summary>
    internal int PhysicalIndex(int i)
    {
        int c = C, hw = Pixels;
        int n = i / (c * hw);
        int r = i - n * c * hw;
        int ch = r / hw;
        int p = r - ch * hw;
        return (n * hw + p) * c + ch;
    }
}
