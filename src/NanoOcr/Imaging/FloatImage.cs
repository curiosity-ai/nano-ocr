namespace NanoOcr.Imaging;

/// <summary>A single-channel float32 image, row-major with no row padding (numpy's <c>float32 [H, W]</c>).</summary>
public sealed class FloatImage
{
    /// <summary>Creates a zero-filled image.</summary>
    public FloatImage(int width, int height)
        : this(width, height, new float[checked(width * height)])
    {
    }

    /// <summary>Wraps existing pixels (not copied).</summary>
    public FloatImage(int width, int height, float[] data)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(height);
        if (data.Length < width * height)
        {
            throw new ArgumentException("The buffer is smaller than the image.", nameof(data));
        }

        Width = width;
        Height = height;
        Data = data;
    }

    /// <summary>Width in pixels (columns).</summary>
    public int Width { get; }

    /// <summary>Height in pixels (rows).</summary>
    public int Height { get; }

    /// <summary>The values, <c>Height × Width</c>, row-major.</summary>
    public float[] Data { get; }

    /// <summary>One row.</summary>
    public Span<float> Row(int y) => Data.AsSpan(y * Width, Width);

    /// <summary>The value at (<paramref name="x"/>, <paramref name="y"/>).</summary>
    public float this[int x, int y]
    {
        get => Data[(y * Width) + x];
        set => Data[(y * Width) + x] = value;
    }

    /// <summary>A deep copy.</summary>
    public FloatImage Clone() => new(Width, Height, Data.AsSpan(0, Width * Height).ToArray());

    /// <summary>Columns <c>[x0, x0 + w)</c> of every row, copied (numpy <c>a[:, x0:x0 + w]</c>).</summary>
    public FloatImage Columns(int x0, int w)
    {
        var r = new FloatImage(w, Height);
        for (int y = 0; y < Height; y++)
        {
            Data.AsSpan((y * Width) + x0, w).CopyTo(r.Data.AsSpan(y * w, w));
        }

        return r;
    }
}
