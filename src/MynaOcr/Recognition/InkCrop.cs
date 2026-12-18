namespace MynaOcr;

/// <summary>
/// A line crop the recognizers read: a float32 ink map, <see cref="Height"/> rows of <see cref="Width"/> values,
/// row-major (Python: the <c>np.float32</c> [rows, w] arrays <c>crop.py</c> cuts).
/// </summary>
public sealed class InkCrop : IHiCrop
{
    public InkCrop(int width, int height, float[] data)
    {
        if (data.Length < width * height) throw new ArgumentException("crop data smaller than the crop", nameof(data));
        Width = width;
        Height = height;
        Data = data;
    }

    /// <summary>Columns (<c>shape[1]</c>).</summary>
    public int Width { get; }

    /// <summary>Rows (<c>shape[0]</c>).</summary>
    public int Height { get; }

    /// <summary>The values, Height × Width, row-major.</summary>
    public float[] Data { get; }

    /// <summary>One row.</summary>
    public ReadOnlySpan<float> Row(int y) => Data.AsSpan(y * Width, Width);

    /// <summary><c>c[:, from:to]</c> (bounds clipped as numpy slicing clips them).</summary>
    public InkCrop Columns(int from, int to)
    {
        from = Math.Clamp(from, 0, Width);
        to = Math.Clamp(to, from, Width);
        if (from == 0 && to == Width) return this;
        int w = to - from;
        var d = new float[w * Height];
        for (int y = 0; y < Height; y++) Data.AsSpan(y * Width + from, w).CopyTo(d.AsSpan(y * w, w));
        return new InkCrop(w, Height, d);
    }

    /// <summary><c>np.rot90(c, 2)</c>.</summary>
    public InkCrop Rotate180()
    {
        var d = new float[Width * Height];
        int n = Width * Height;
        for (int i = 0; i < n; i++) d[i] = Data[n - 1 - i];
        return new InkCrop(Width, Height, d);
    }

    InkCrop IHiCrop.Get() => this;
}

/// <summary>
/// A taller crop of a line, cut when a group recognizer asks for it (Python: a plain array, or <c>crop.LazyHi</c> /
/// <c>crop.TallHi</c> and their <c>.get()</c>).
/// </summary>
public interface IHiCrop
{
    /// <summary>The crop (cut on first use and kept).</summary>
    InkCrop Get();
}
