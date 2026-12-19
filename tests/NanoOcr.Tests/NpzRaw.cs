using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;

namespace NanoOcr.Tests;

/// <summary>
/// An array from an <c>.npz</c> with its numpy dtype kept (the <see cref="Npz"/> reader narrows float64 and widens
/// every integer type, which the imaging and detection tests cannot afford).
/// </summary>
internal sealed record NpyArray(string Dtype, int[] Shape, byte[] Raw)
{
    public int Length => Shape.Aggregate(1, (a, b) => a * b);
    public int Rows => Shape.Length > 0 ? Shape[0] : 1;
    public int Cols => Shape.Length > 1 ? Shape[1] : 1;

    public byte[] Bytes => Dtype is "|u1" or "|b1" ? Raw : throw new InvalidDataException($"dtype {Dtype}, not uint8");

    public float[] Floats => Dtype == "<f4" ? Cast<float>() : Dtype == "<f8" ? [.. Cast<double>().Select(v => (float)v)] : throw new InvalidDataException($"dtype {Dtype}");

    public double[] Doubles => Dtype switch
    {
        "<f8" => Cast<double>(),
        "<f4" => [.. Cast<float>().Select(v => (double)v)],
        "<i8" => [.. Cast<long>().Select(v => (double)v)],
        "<i4" => [.. Cast<int>().Select(v => (double)v)],
        _ => throw new InvalidDataException($"dtype {Dtype}"),
    };

    public long[] Longs => Dtype switch
    {
        "<i8" => Cast<long>(),
        "<i4" => [.. Cast<int>().Select(v => (long)v)],
        "|u1" or "|b1" => [.. Raw.Select(v => (long)v)],
        "<u2" => [.. Cast<ushort>().Select(v => (long)v)],
        _ => throw new InvalidDataException($"dtype {Dtype}"),
    };

    public int[] Ints => [.. Longs.Select(v => (int)v)];

    public double Scalar => Dtype is "|b1" ? Raw[0] : Doubles[0];

    public bool Bool => Raw[0] != 0;

    private T[] Cast<T>() where T : struct => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, T>(Raw.AsSpan(0, Length * System.Runtime.CompilerServices.Unsafe.SizeOf<T>())).ToArray();
}

internal static partial class NpzRaw
{
    public static Dictionary<string, NpyArray> Load(string path)
    {
        using ZipArchive zip = ZipFile.OpenRead(path);
        var d = new Dictionary<string, NpyArray>();
        foreach (ZipArchiveEntry e in zip.Entries)
        {
            using Stream s = e.Open();
            using var ms = new MemoryStream();
            s.CopyTo(ms);
            d[e.Name.EndsWith(".npy", StringComparison.Ordinal) ? e.Name[..^4] : e.Name] = Parse(ms.ToArray());
        }

        return d;
    }

    public static NpyArray Parse(byte[] bytes)
    {
        int major = bytes[6];
        int headerLen = major == 1 ? BitConverter.ToUInt16(bytes, 8) : BitConverter.ToInt32(bytes, 8);
        int start = major == 1 ? 10 : 12;
        string header = Encoding.ASCII.GetString(bytes, start, headerLen);
        string descr = Descr().Match(header).Groups[1].Value;
        if (header.Contains("'fortran_order': True", StringComparison.Ordinal))
        {
            throw new NotSupportedException("Fortran-order arrays.");
        }

        int[] shape = [.. Shape().Match(header).Groups[1].Value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse)];
        return new NpyArray(descr, shape, bytes[(start + headerLen)..]);
    }

    [GeneratedRegex(@"'descr':\s*'([^']+)'")]
    private static partial Regex Descr();

    [GeneratedRegex(@"'shape':\s*\(([^)]*)\)")]
    private static partial Regex Shape();
}
