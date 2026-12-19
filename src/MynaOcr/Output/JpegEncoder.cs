using MynaOcr.Imaging;

namespace MynaOcr;

/// <summary>
/// <c>cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, q])</c> for a single-channel 8-bit image, byte for byte: what
/// OpenCV 4.x's bundled libjpeg-turbo 3.1 writes with OpenCV's defaults (baseline, sequential, no optimised Huffman tables,
/// no restart markers, JFIF APP0 with a 1:1 density): the quality-scaled standard luminance table, the integer slow DCT
/// (<c>jfdctint.c</c>), libjpeg-turbo's reciprocal quantisation (<c>jcdctmgr.c: compute_reciprocal</c>, which its SIMD
/// quantiser uses), the right and bottom edges padded by replication (<c>jcsample.c: expand_right_edge</c>,
/// <c>jcprepct.c: expand_bottom_edge</c>) and the standard Huffman tables (<c>jstdhuff.c</c>).
/// </summary>
public static class JpegEncoder
{
    private static readonly int[] ZigZag =
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    private static readonly int[] StdLuminanceQuant =
    [
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
    ];

    private static readonly byte[] DcBits = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
    private static readonly byte[] DcVals = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    private static readonly byte[] AcBits = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];

    private static readonly byte[] AcVals =
    [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1,
        0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26,
        0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56,
        0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85,
        0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa,
        0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6,
        0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ];

    /// <summary><c>jchuff.c: jpeg_make_c_derived_tbl</c>: code and length per symbol.</summary>
    private static (uint[] Code, byte[] Size) DeriveTable(byte[] bits, byte[] vals)
    {
        var huffsize = new List<byte>();
        for (int l = 1; l <= 16; l++)
            for (int i = 0; i < bits[l - 1]; i++) huffsize.Add((byte)l);
        var huffcode = new uint[huffsize.Count];
        uint code = 0;
        int si = huffsize.Count > 0 ? huffsize[0] : 0, p = 0;
        while (p < huffsize.Count)
        {
            while (p < huffsize.Count && huffsize[p] == si) huffcode[p++] = code++;
            code <<= 1;
            si++;
        }

        var ehufco = new uint[256];
        var ehufsi = new byte[256];
        for (int i = 0; i < huffsize.Count; i++)
        {
            ehufco[vals[i]] = huffcode[i];
            ehufsi[vals[i]] = huffsize[i];
        }

        return (ehufco, ehufsi);
    }

    private static readonly (uint[] Code, byte[] Size) Dc = DeriveTable(DcBits, DcVals);
    private static readonly (uint[] Code, byte[] Size) Ac = DeriveTable(AcBits, AcVals);

    /// <summary><c>jcparam.c: jpeg_quality_scaling</c> + <c>jpeg_add_quant_table</c> (force_baseline): the luminance table, natural order.</summary>
    internal static int[] QuantTable(int quality)
    {
        quality = Math.Clamp(quality, 1, 100);
        int scale = quality < 50 ? 5000 / quality : 200 - quality * 2;
        var q = new int[64];
        for (int i = 0; i < 64; i++)
        {
            long temp = ((long)StdLuminanceQuant[i] * scale + 50) / 100;
            q[i] = (int)Math.Clamp(temp, 1, 255);
        }

        return q;
    }

    /// <summary><c>jcdctmgr.c: compute_reciprocal</c> with 16-bit DCTELEM: (reciprocal, correction, shift r).</summary>
    private static (uint Recip, uint Corr, int Shift) Reciprocal(int divisor)
    {
        int b = 31 - System.Numerics.BitOperations.LeadingZeroCount((uint)divisor);   // flss(divisor) - 1
        int r = 16 + b;
        uint fq = (uint)((1UL << r) / (uint)divisor);
        uint fr = (uint)((1UL << r) % (uint)divisor);
        uint c = (uint)divisor / 2;
        if (fr == 0)
        {
            fq >>= 1;
            r--;
        }
        else if (fr <= (uint)divisor / 2)
        {
            c++;
        }
        else
        {
            fq++;
        }

        return ((ushort)fq, (ushort)c, r);
    }

    private const int ConstBits = 13, Pass1Bits = 2;
    private const int Fix0_298631336 = 2446, Fix0_390180644 = 3196, Fix0_541196100 = 4433, Fix0_765366865 = 6270,
        Fix0_899976223 = 7373, Fix1_175875602 = 9633, Fix1_501321110 = 12299, Fix1_847759065 = 15137, Fix1_961570560 = 16069,
        Fix2_053119869 = 16819, Fix2_562915447 = 20995, Fix3_072711026 = 25172;

    private static int Descale(int x, int n) => (x + (1 << (n - 1))) >> n;

    /// <summary><c>jfdctint.c: jpeg_fdct_islow</c> in place (results scaled up by 8; 16-bit storage between the passes).</summary>
    private static void FdctIslow(Span<short> data)
    {
        for (int row = 0; row < 8; row++)
        {
            Span<short> d = data.Slice(row * 8, 8);
            int tmp0 = d[0] + d[7], tmp7 = d[0] - d[7], tmp1 = d[1] + d[6], tmp6 = d[1] - d[6];
            int tmp2 = d[2] + d[5], tmp5 = d[2] - d[5], tmp3 = d[3] + d[4], tmp4 = d[3] - d[4];
            int tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
            d[0] = (short)((tmp10 + tmp11) << Pass1Bits);
            d[4] = (short)((tmp10 - tmp11) << Pass1Bits);
            int z1 = (tmp12 + tmp13) * Fix0_541196100;
            d[2] = (short)Descale(z1 + tmp13 * Fix0_765366865, ConstBits - Pass1Bits);
            d[6] = (short)Descale(z1 + tmp12 * -Fix1_847759065, ConstBits - Pass1Bits);
            z1 = tmp4 + tmp7;
            int z2 = tmp5 + tmp6, z3 = tmp4 + tmp6, z4 = tmp5 + tmp7;
            int z5 = (z3 + z4) * Fix1_175875602;
            tmp4 *= Fix0_298631336;
            tmp5 *= Fix2_053119869;
            tmp6 *= Fix3_072711026;
            tmp7 *= Fix1_501321110;
            z1 *= -Fix0_899976223;
            z2 *= -Fix2_562915447;
            z3 *= -Fix1_961570560;
            z4 *= -Fix0_390180644;
            z3 += z5;
            z4 += z5;
            d[7] = (short)Descale(tmp4 + z1 + z3, ConstBits - Pass1Bits);
            d[5] = (short)Descale(tmp5 + z2 + z4, ConstBits - Pass1Bits);
            d[3] = (short)Descale(tmp6 + z2 + z3, ConstBits - Pass1Bits);
            d[1] = (short)Descale(tmp7 + z1 + z4, ConstBits - Pass1Bits);
        }

        for (int col = 0; col < 8; col++)
        {
            int d0 = data[col], d1 = data[8 + col], d2 = data[16 + col], d3 = data[24 + col];
            int d4 = data[32 + col], d5 = data[40 + col], d6 = data[48 + col], d7 = data[56 + col];
            int tmp0 = d0 + d7, tmp7 = d0 - d7, tmp1 = d1 + d6, tmp6 = d1 - d6;
            int tmp2 = d2 + d5, tmp5 = d2 - d5, tmp3 = d3 + d4, tmp4 = d3 - d4;
            int tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;
            data[col] = (short)Descale(tmp10 + tmp11, Pass1Bits);
            data[32 + col] = (short)Descale(tmp10 - tmp11, Pass1Bits);
            int z1 = (tmp12 + tmp13) * Fix0_541196100;
            data[16 + col] = (short)Descale(z1 + tmp13 * Fix0_765366865, ConstBits + Pass1Bits);
            data[48 + col] = (short)Descale(z1 + tmp12 * -Fix1_847759065, ConstBits + Pass1Bits);
            z1 = tmp4 + tmp7;
            int z2 = tmp5 + tmp6, z3 = tmp4 + tmp6, z4 = tmp5 + tmp7;
            int z5 = (z3 + z4) * Fix1_175875602;
            tmp4 *= Fix0_298631336;
            tmp5 *= Fix2_053119869;
            tmp6 *= Fix3_072711026;
            tmp7 *= Fix1_501321110;
            z1 *= -Fix0_899976223;
            z2 *= -Fix2_562915447;
            z3 *= -Fix1_961570560;
            z4 *= -Fix0_390180644;
            z3 += z5;
            z4 += z5;
            data[56 + col] = (short)Descale(tmp4 + z1 + z3, ConstBits + Pass1Bits);
            data[40 + col] = (short)Descale(tmp5 + z2 + z4, ConstBits + Pass1Bits);
            data[24 + col] = (short)Descale(tmp6 + z2 + z3, ConstBits + Pass1Bits);
            data[8 + col] = (short)Descale(tmp7 + z1 + z4, ConstBits + Pass1Bits);
        }
    }

    /// <summary>MSB-first entropy-coded output with 0xFF stuffing (<c>jchuff.c</c>).</summary>
    private sealed class BitWriter(MemoryStream ms)
    {
        private ulong acc;
        private int n;

        public void Put(uint code, int size)
        {
            acc = (acc << size) | (code & ((1u << size) - 1));
            n += size;
            while (n >= 8)
            {
                byte b = (byte)(acc >> (n - 8));
                ms.WriteByte(b);
                if (b == 0xFF) ms.WriteByte(0);
                n -= 8;
            }
        }

        /// <summary><c>flush_bits</c>: pad the last byte with 1-bits.</summary>
        public void Flush()
        {
            // emit_bits(0x7F, 7), then the partial byte is dropped: a pending partial byte is completed with 1-bits
            if (n > 0) Put((1u << (8 - n)) - 1, 8 - n);
        }
    }

    private static int NBits(int v)
    {
        uint a = (uint)Math.Abs(v);
        return a == 0 ? 0 : 32 - System.Numerics.BitOperations.LeadingZeroCount(a);
    }

    /// <summary>
    /// <c>cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]</c>: the JPEG file bytes of a grayscale image.
    /// </summary>
    public static byte[] Encode(GrayImage image, int quality = 95)
    {
        int w = image.Width, h = image.Height;
        int[] q = QuantTable(quality);
        var recip = new (uint Recip, uint Corr, int Shift)[64];
        for (int i = 0; i < 64; i++) recip[i] = Reciprocal(q[i] << 3);

        using var ms = new MemoryStream(w * h / 8 + 1024);
        ms.Write([0xFF, 0xD8]);
        // APP0 JFIF 1.01, density unit 0, 1:1, no thumbnail
        ms.Write([0xFF, 0xE0, 0x00, 0x10, (byte)'J', (byte)'F', (byte)'I', (byte)'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0]);
        // DQT: table 0, 8-bit, zigzag order
        ms.Write([0xFF, 0xDB, 0x00, 0x43, 0x00]);
        for (int i = 0; i < 64; i++) ms.WriteByte((byte)q[ZigZag[i]]);
        // SOF0
        ms.Write([0xFF, 0xC0, 0x00, 0x0B, 8, (byte)(h >> 8), (byte)h, (byte)(w >> 8), (byte)w, 1, 1, 0x11, 0]);
        // DHT: DC 0, AC 0
        WriteDht(ms, 0x00, DcBits, DcVals);
        WriteDht(ms, 0x10, AcBits, AcVals);
        // SOS
        ms.Write([0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 0, 63, 0]);

        var bw = new BitWriter(ms);
        int bw8 = (w + 7) / 8, bh8 = (h + 7) / 8;
        Span<short> block = stackalloc short[64];
        Span<int> coef = stackalloc int[64];
        int lastDc = 0;
        byte[] px = image.Pixels;
        for (int by = 0; by < bh8; by++)
        {
            for (int bx = 0; bx < bw8; bx++)
            {
                for (int y = 0; y < 8; y++)
                {
                    int sy = Math.Min(by * 8 + y, h - 1);   // bottom edge: the last row repeated
                    int rowOff = sy * w;
                    for (int x = 0; x < 8; x++)
                    {
                        int sx = Math.Min(bx * 8 + x, w - 1);   // right edge: the last column repeated
                        block[y * 8 + x] = (short)(px[rowOff + sx] - 128);
                    }
                }

                FdctIslow(block);
                for (int i = 0; i < 64; i++)
                {
                    int t = block[i];
                    var (rc, corr, shift) = recip[i];
                    if (t < 0)
                    {
                        uint product = (uint)(-t + corr) * rc;
                        coef[i] = -(short)(product >> shift);
                    }
                    else
                    {
                        uint product = (uint)(t + corr) * rc;
                        coef[i] = (short)(product >> shift);
                    }
                }

                // DC
                int diff = coef[0] - lastDc;
                lastDc = coef[0];
                int nb = NBits(diff);
                bw.Put(Dc.Code[nb], Dc.Size[nb]);
                if (nb > 0) bw.Put((uint)(diff < 0 ? diff - 1 : diff), nb);
                // AC
                int run = 0;
                for (int k = 1; k < 64; k++)
                {
                    int v = coef[ZigZag[k]];
                    if (v == 0)
                    {
                        run++;
                        continue;
                    }

                    while (run > 15)
                    {
                        bw.Put(Ac.Code[0xF0], Ac.Size[0xF0]);
                        run -= 16;
                    }

                    nb = NBits(v);
                    int sym = (run << 4) + nb;
                    bw.Put(Ac.Code[sym], Ac.Size[sym]);
                    bw.Put((uint)(v < 0 ? v - 1 : v), nb);
                    run = 0;
                }

                if (run > 0) bw.Put(Ac.Code[0], Ac.Size[0]);
            }
        }

        bw.Flush();
        ms.Write([0xFF, 0xD9]);
        return ms.ToArray();
    }

    private static void WriteDht(MemoryStream ms, byte tc, byte[] bits, byte[] vals)
    {
        int len = 2 + 1 + 16 + vals.Length;
        ms.Write([0xFF, 0xC4, (byte)(len >> 8), (byte)len, tc]);
        ms.Write(bits);
        ms.Write(vals);
    }
}
