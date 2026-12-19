using System.Buffers.Binary;
using System.IO.Compression;

namespace MynaOcr.Imaging;

/// <summary>
/// A minimal PNG decoder that returns the stored samples as they are (no colour management, no premultiplication,
/// 16-bit samples kept): what <c>cv2.imread(path, IMREAD_UNCHANGED)</c> hands <c>pipeline._over_white</c> for the
/// colour types with an alpha channel. Supports every bit depth, colour type and Adam7 interlacing; palette and
/// sub-byte samples are returned as indices / raw values (the pipeline only asks for colour types 4 and 6).
/// </summary>
internal static class PngDecoder
{
    /// <summary>Decoded samples: <c>Height × Width × Channels</c>, row-major, as ushort (8-bit samples are 0..255).</summary>
    internal sealed record Image(int Width, int Height, int Channels, int BitDepth, int ColorType, ushort[] Samples);

    private static readonly byte[] Signature = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    internal static bool IsPng(ReadOnlySpan<byte> b) => b.Length >= 8 && b[..8].SequenceEqual(Signature);

    internal static Image? Decode(byte[] data)
    {
        if (!IsPng(data))
        {
            return null;
        }

        int pos = 8, w = 0, h = 0, depth = 0, ctype = 0, interlace = 0;
        using var idat = new MemoryStream();
        while (pos + 8 <= data.Length)
        {
            int len = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(pos));
            string type = System.Text.Encoding.ASCII.GetString(data, pos + 4, 4);
            if (len < 0 || pos + 12 + len > data.Length)
            {
                return null;
            }

            ReadOnlySpan<byte> body = data.AsSpan(pos + 8, len);
            if (type == "IHDR")
            {
                w = BinaryPrimitives.ReadInt32BigEndian(body);
                h = BinaryPrimitives.ReadInt32BigEndian(body[4..]);
                depth = body[8];
                ctype = body[9];
                interlace = body[12];
            }
            else if (type == "IDAT")
            {
                idat.Write(body);
            }
            else if (type == "IEND")
            {
                break;
            }

            pos += 12 + len;
        }

        int channels = ctype switch { 0 => 1, 2 => 3, 3 => 1, 4 => 2, 6 => 4, _ => 0 };
        if (w <= 0 || h <= 0 || channels == 0 || depth is not (1 or 2 or 4 or 8 or 16))
        {
            return null;
        }

        idat.Position = 0;
        using var z = new ZLibStream(idat, CompressionMode.Decompress);
        using var raw = new MemoryStream();
        z.CopyTo(raw);
        byte[] inflated = raw.ToArray();
        var samples = new ushort[w * h * channels];
        int bitsPerPixel = channels * depth;
        int bpp = Math.Max(1, bitsPerPixel / 8);
        int offset = 0;
        if (interlace == 0)
        {
            Pass(inflated, ref offset, w, h, bitsPerPixel, bpp, channels, depth, samples, w, 0, 0, 1, 1);
        }
        else
        {
            int[] x0 = [0, 4, 0, 2, 0, 1, 0], y0 = [0, 0, 4, 0, 2, 0, 1], dx = [8, 8, 4, 4, 2, 2, 1], dy = [8, 8, 8, 4, 4, 2, 2];
            for (int p = 0; p < 7; p++)
            {
                int pw = (w - x0[p] + dx[p] - 1) / dx[p], ph = (h - y0[p] + dy[p] - 1) / dy[p];
                if (pw > 0 && ph > 0)
                {
                    Pass(inflated, ref offset, pw, ph, bitsPerPixel, bpp, channels, depth, samples, w, x0[p], y0[p], dx[p], dy[p]);
                }
            }
        }

        return new Image(w, h, channels, depth, ctype, samples);
    }

    private static void Pass(byte[] src, ref int offset, int pw, int ph, int bitsPerPixel, int bpp, int channels, int depth,
                             ushort[] dst, int w, int x0, int y0, int dx, int dy)
    {
        int stride = ((pw * bitsPerPixel) + 7) / 8;
        var prev = new byte[stride];
        var cur = new byte[stride];
        for (int y = 0; y < ph; y++)
        {
            if (offset + 1 + stride > src.Length)
            {
                throw new InvalidDataException("truncated PNG data");
            }

            int filter = src[offset];
            Array.Copy(src, offset + 1, cur, 0, stride);
            offset += 1 + stride;
            for (int i = 0; i < stride; i++)
            {
                int a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
                cur[i] = filter switch
                {
                    0 => cur[i],
                    1 => (byte)(cur[i] + a),
                    2 => (byte)(cur[i] + b),
                    3 => (byte)(cur[i] + ((a + b) >> 1)),
                    4 => (byte)(cur[i] + Paeth(a, b, c)),
                    _ => throw new InvalidDataException("bad PNG filter"),
                };
            }

            int ry = y0 + (y * dy);
            for (int x = 0; x < pw; x++)
            {
                int rx = x0 + (x * dx);
                for (int c = 0; c < channels; c++)
                {
                    int sIndex = (x * channels) + c;
                    ushort v = depth switch
                    {
                        16 => (ushort)((cur[sIndex * 2] << 8) | cur[(sIndex * 2) + 1]),
                        8 => cur[sIndex],
                        _ => (ushort)((cur[sIndex * depth / 8] >> (8 - depth - (sIndex * depth % 8))) & ((1 << depth) - 1)),
                    };
                    dst[(((ry * w) + rx) * channels) + c] = v;
                }
            }

            (prev, cur) = (cur, prev);
        }
    }

    private static int Paeth(int a, int b, int c)
    {
        int p = a + b - c, pa = Math.Abs(p - a), pb = Math.Abs(p - b), pc = Math.Abs(p - c);
        return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    }
}
