using System.IO.Compression;
using System.Text;

namespace NanoOcr;

/// <summary>
/// The numpy arrays the recognition passes load (<c>np.load</c> of <c>.npy</c> / <c>.npz</c>): little-endian
/// integer arrays, C order, widened to <see cref="long"/> (byte arrays kept as bytes).
/// </summary>
internal sealed class NpyArray
{
    public required string Descr { get; init; }
    public required int[] Shape { get; init; }
    public byte[]? Bytes { get; init; }
    public long[]? Longs { get; init; }

    public int Length => Bytes?.Length ?? Longs!.Length;

    /// <summary>A 0-d or one-element array as a number.</summary>
    public long Scalar => Bytes is not null ? Bytes[0] : Longs![0];

    public static Dictionary<string, NpyArray> LoadNpz(string path)
    {
        var result = new Dictionary<string, NpyArray>(StringComparer.Ordinal);
        using ZipArchive zip = ZipFile.OpenRead(path);
        foreach (ZipArchiveEntry e in zip.Entries)
        {
            string name = e.FullName.EndsWith(".npy", StringComparison.Ordinal) ? e.FullName[..^4] : e.FullName;
            using Stream s = e.Open();
            using var ms = new MemoryStream();
            s.CopyTo(ms);
            result[name] = Parse(ms.ToArray());
        }

        return result;
    }

    public static NpyArray LoadNpy(string path) => Parse(File.ReadAllBytes(path));

    public static NpyArray Parse(byte[] b)
    {
        if (b.Length < 10 || b[0] != 0x93 || Encoding.ASCII.GetString(b, 1, 5) != "NUMPY")
            throw new InvalidDataException("not an .npy array");
        int major = b[6];
        int hlen = major == 1 ? BitConverter.ToUInt16(b, 8) : BitConverter.ToInt32(b, 8);
        int start = major == 1 ? 10 : 12;
        string header = Encoding.ASCII.GetString(b, start, hlen);
        if (header.Contains("'fortran_order': True", StringComparison.Ordinal))
            throw new NotSupportedException("Fortran-order arrays");
        string descr = Between(header, "'descr': '", "'");
        string shapeText = Between(header, "'shape': (", ")");
        int[] shape = [.. shapeText.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse)];
        int n = 1;
        foreach (int d in shape) n *= d;
        ReadOnlySpan<byte> data = b.AsSpan(start + hlen);
        switch (descr)
        {
            case "|u1" or "|b1" or "<u1":
                return new NpyArray { Descr = descr, Shape = shape, Bytes = data[..n].ToArray() };
            case "<i8" or "<u8":
            {
                var a = new long[n];
                for (int i = 0; i < n; i++) a[i] = BitConverter.ToInt64(data.Slice(8 * i, 8));
                return new NpyArray { Descr = descr, Shape = shape, Longs = a };
            }

            case "<i4":
            {
                var a = new long[n];
                for (int i = 0; i < n; i++) a[i] = BitConverter.ToInt32(data.Slice(4 * i, 4));
                return new NpyArray { Descr = descr, Shape = shape, Longs = a };
            }

            case "<u4":
            {
                var a = new long[n];
                for (int i = 0; i < n; i++) a[i] = BitConverter.ToUInt32(data.Slice(4 * i, 4));
                return new NpyArray { Descr = descr, Shape = shape, Longs = a };
            }

            default:
                throw new NotSupportedException($"npy dtype {descr}");
        }
    }

    private static string Between(string s, string a, string b)
    {
        int i = s.IndexOf(a, StringComparison.Ordinal);
        if (i < 0) throw new InvalidDataException($"npy header without {a}");
        i += a.Length;
        int j = s.IndexOf(b, i, StringComparison.Ordinal);
        return s[i..j];
    }
}
