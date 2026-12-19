using System.Buffers.Binary;

namespace MynaOcr.Imaging;

/// <summary>
/// What <c>cv2.imread(path, IMREAD_GRAYSCALE)</c> returns for a JPEG: OpenCV asks libjpeg(-turbo) for
/// <c>JCS_GRAYSCALE</c> output, which for a YCbCr or one-component file is the <b>luminance plane as decoded</b> — no
/// colour conversion and no chroma at all — through the accurate integer IDCT (<c>jidctint.c: jpeg_idct_islow</c>,
/// libjpeg's default <c>JDCT_ISLOW</c>, whose SIMD versions are bit-exact to the C), followed by OpenCV's EXIF
/// orientation (<c>ApplyExifOrientation</c>). Decoding to RGB and weighting the channels instead differs by up to ~30
/// levels on saturated colours, which moves every model input of a colour JPEG page.
/// <para>Huffman sequential (SOF0/SOF1) and progressive (SOF2) 8-bit files, any sampling where the luminance has the
/// largest factors, restart intervals. Anything else — arithmetic coding, 12-bit or lossless, RGB / CMYK / YCCK
/// colour, a progressive file whose luminance is not fully refined (libjpeg would smooth its blocks), malformed
/// streams — returns null, and the caller falls back to SkiaSharp.</para>
/// </summary>
internal static class JpegDecoder
{
    private const int ConstBits = 13, Pass1Bits = 2;

    private const long Fix0298631336 = 2446, Fix0390180644 = 3196, Fix0541196100 = 4433, Fix0765366865 = 6270,
        Fix0899976223 = 7373, Fix1175875602 = 9633, Fix1501321110 = 12299, Fix1847759065 = 15137, Fix1961570560 = 16069,
        Fix2053119869 = 16819, Fix2562915447 = 20995, Fix3072711026 = 25172;

    /// <summary>jpeg_natural_order: zig-zag index → natural (row-major) index, with libjpeg's 16 extra entries.</summary>
    private static readonly int[] Natural =
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
        28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
        54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    ];

    internal static bool IsJpeg(ReadOnlySpan<byte> b) => b.Length > 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF;

    private sealed class Component
    {
        public int Id, H, V, Tq;
        public int BlocksW, BlocksH;   // allocated (MCU-padded) block grid
        public short[] Coef = [];
        public int[]? Quant;           // latched at the first scan containing the component
        public int Pred;
        public readonly int[] CoefBits = Enumerable.Repeat(-1, 64).ToArray();
    }

    private sealed class Huffman
    {
        // fast lookup on 9 bits: (length << 8) | symbol, 0 when the code is longer
        public readonly ushort[] Fast = new ushort[512];
        public readonly int[] MaxCode = new int[18];
        public readonly int[] ValOffset = new int[18];
        public byte[] Values = [];

        public static Huffman? Build(ReadOnlySpan<byte> counts, ReadOnlySpan<byte> values)
        {
            var t = new Huffman { Values = values.ToArray() };
            int code = 0, k = 0;
            for (int len = 1; len <= 16; len++)
            {
                int n = counts[len - 1];
                t.ValOffset[len] = k - code;
                if (n > 0)
                {
                    for (int i = 0; i < n; i++, k++, code++)
                    {
                        if (len <= 9)
                        {
                            int lo = code << (9 - len), hi = (code + 1) << (9 - len);
                            for (int f = lo; f < hi; f++)
                            {
                                t.Fast[f] = (ushort)((len << 8) | values[k]);
                            }
                        }
                    }

                    t.MaxCode[len] = code - 1;
                }
                else
                {
                    t.MaxCode[len] = -1;
                }

                if (code > (1 << len))
                {
                    return null;
                }

                code <<= 1;
            }

            t.MaxCode[17] = int.MaxValue;
            return t;
        }
    }

    /// <summary>Entropy-coded data reader: byte stuffing removed; at a marker (or the end) it feeds zeros, as libjpeg does.</summary>
    private sealed class Bits(byte[] data, int pos)
    {
        private ulong _buf;
        private int _n;
        public int Pos = pos;
        public bool AtMarker;

        private void Fill()
        {
            while (_n <= 56)
            {
                int b = 0;
                if (!AtMarker)
                {
                    if (Pos >= data.Length)
                    {
                        AtMarker = true;
                    }
                    else if (data[Pos] == 0xFF)
                    {
                        int next = Pos + 1 < data.Length ? data[Pos + 1] : -1;
                        if (next == 0x00)
                        {
                            b = 0xFF;
                            Pos += 2;
                        }
                        else
                        {
                            AtMarker = true;
                        }
                    }
                    else
                    {
                        b = data[Pos++];
                    }
                }

                _buf |= (ulong)b << (56 - _n);
                _n += 8;
            }
        }

        public int Get(int n)
        {
            if (n == 0)
            {
                return 0;
            }

            if (_n < n)
            {
                Fill();
            }

            int v = (int)(_buf >> (64 - n));
            _buf <<= n;
            _n -= n;
            return v;
        }

        public int Bit() => Get(1);

        public int Decode(Huffman t)
        {
            if (_n < 16)
            {
                Fill();
            }

            int f = t.Fast[(int)(_buf >> 55)];
            if (f != 0)
            {
                int len = f >> 8;
                _buf <<= len;
                _n -= len;
                return f & 0xFF;
            }

            int code = (int)(_buf >> 54);   // 10 bits
            int l = 10;
            while (code > t.MaxCode[l])
            {
                l++;
                if (l > 16)
                {
                    throw new InvalidDataException("bad Huffman code");
                }

                code = (int)(_buf >> (64 - l));
            }

            _buf <<= l;
            _n -= l;
            return t.Values[code + t.ValOffset[l]];
        }

        /// <summary>Skips to the next marker and past it if it is RSTn; resets the bit buffer.</summary>
        public void Restart()
        {
            _buf = 0;
            _n = 0;
            AtMarker = false;
            while (Pos + 1 < data.Length && !(data[Pos] == 0xFF && data[Pos + 1] != 0x00 && data[Pos + 1] != 0xFF))
            {
                Pos++;
            }

            if (Pos + 1 < data.Length && data[Pos + 1] is >= 0xD0 and <= 0xD7)
            {
                Pos += 2;
            }
        }

        /// <summary>The position after the scan's data: the next marker (fill bytes skipped by the caller).</summary>
        public int End()
        {
            int p = Pos;
            while (p + 1 < data.Length && !(data[p] == 0xFF && data[p + 1] != 0x00 && data[p + 1] is < 0xD0 or > 0xD7))
            {
                p++;
            }

            return p;
        }
    }

    private static int Extend(int v, int s) => s == 0 ? 0 : v < (1 << (s - 1)) ? v + (-1 << s) + 1 : v;

    /// <summary>Decodes <paramref name="data"/> to its luminance plane, oriented by its EXIF tag; null when unsupported.</summary>
    internal static GrayImage? DecodeGray(byte[] data)
    {
        try
        {
            return Decode(data);
        }
        catch (Exception e) when (e is InvalidDataException or IndexOutOfRangeException or ArgumentException or OverflowException)
        {
            return null;
        }
    }

    private static GrayImage? Decode(byte[] d)
    {
        if (!IsJpeg(d))
        {
            return null;
        }

        var quant = new int[4][];
        var dc = new Huffman?[4];
        var ac = new Huffman?[4];
        Component[] comps = [];
        int width = 0, height = 0, hmax = 1, vmax = 1, mcusX = 0, mcusY = 0, restart = 0, orientation = 1;
        bool progressive = false, frame = false, jfif = false, adobe = false;
        int adobeTransform = -1;
        int pos = 2;
        while (true)
        {
            // next marker: 0xFF, any fill 0xFFs, the code
            while (pos < d.Length && d[pos] != 0xFF)
            {
                pos++;
            }

            while (pos < d.Length && d[pos] == 0xFF)
            {
                pos++;
            }

            if (pos >= d.Length)
            {
                break;
            }

            int m = d[pos++];
            if (m == 0xD9)
            {
                break;
            }

            if (m is >= 0xD0 and <= 0xD7 or 0x01)
            {
                continue;
            }

            int len = BinaryPrimitives.ReadUInt16BigEndian(d.AsSpan(pos));
            ReadOnlySpan<byte> seg = d.AsSpan(pos + 2, len - 2);
            int segEnd = pos + len;
            switch (m)
            {
                case 0xC0 or 0xC1 or 0xC2:
                {
                    if (frame || seg[0] != 8)
                    {
                        return null;
                    }

                    frame = true;
                    progressive = m == 0xC2;
                    height = BinaryPrimitives.ReadUInt16BigEndian(seg[1..]);
                    width = BinaryPrimitives.ReadUInt16BigEndian(seg[3..]);
                    int nc = seg[5];
                    if (width == 0 || height == 0 || nc is not (1 or 3))
                    {
                        return null;
                    }

                    comps = new Component[nc];
                    for (int i = 0; i < nc; i++)
                    {
                        comps[i] = new Component { Id = seg[6 + (3 * i)], H = seg[7 + (3 * i)] >> 4, V = seg[7 + (3 * i)] & 15, Tq = seg[8 + (3 * i)] & 3 };
                        if (comps[i].H is < 1 or > 4 || comps[i].V is < 1 or > 4)
                        {
                            return null;
                        }

                        hmax = Math.Max(hmax, comps[i].H);
                        vmax = Math.Max(vmax, comps[i].V);
                    }

                    mcusX = (width + (8 * hmax) - 1) / (8 * hmax);
                    mcusY = (height + (8 * vmax) - 1) / (8 * vmax);
                    foreach (Component c in comps)
                    {
                        c.BlocksW = mcusX * c.H;
                        c.BlocksH = mcusY * c.V;
                        c.Coef = new short[checked(c.BlocksW * c.BlocksH * 64)];
                    }

                    break;
                }

                case >= 0xC3 and <= 0xCF and not 0xC4 and not 0xC8 and not 0xCC:
                    return null;   // lossless, hierarchical or arithmetic-coded
                case 0xC4:
                {
                    int p = 0;
                    while (p < seg.Length)
                    {
                        int tc = seg[p] >> 4, th = seg[p] & 15;
                        ReadOnlySpan<byte> counts = seg.Slice(p + 1, 16);
                        int total = 0;
                        foreach (byte c in counts)
                        {
                            total += c;
                        }

                        Huffman? t = Huffman.Build(counts, seg.Slice(p + 17, total));
                        if (t is null || th > 3 || tc > 1)
                        {
                            return null;
                        }

                        (tc == 0 ? dc : ac)[th] = t;
                        p += 17 + total;
                    }

                    break;
                }

                case 0xDB:
                {
                    int p = 0;
                    while (p < seg.Length)
                    {
                        int pq = seg[p] >> 4, tq = seg[p] & 15;
                        if (tq > 3)
                        {
                            return null;
                        }

                        var q = new int[64];
                        for (int k = 0; k < 64; k++)
                        {
                            q[Natural[k]] = pq == 0 ? seg[p + 1 + k] : BinaryPrimitives.ReadUInt16BigEndian(seg[(p + 1 + (2 * k))..]);
                        }

                        quant[tq] = q;
                        p += 1 + (pq == 0 ? 64 : 128);
                    }

                    break;
                }

                case 0xDD:
                    restart = BinaryPrimitives.ReadUInt16BigEndian(seg);
                    break;
                case 0xE0:
                    jfif |= seg.Length >= 5 && seg[..5].SequenceEqual("JFIF\0"u8);
                    break;
                case 0xE1:
                    if (seg.Length >= 6 && seg[..6].SequenceEqual("Exif\0\0"u8))
                    {
                        orientation = ExifOrientation(seg[6..]);
                    }

                    break;
                case 0xEE:
                    if (seg.Length >= 12 && seg[..5].SequenceEqual("Adobe"u8))
                    {
                        adobe = true;
                        adobeTransform = seg[11];
                    }

                    break;
                case 0xDA:
                {
                    if (!frame)
                    {
                        return null;
                    }

                    int ns = seg[0];
                    var sc = new Component[ns];
                    var sdc = new Huffman?[ns];
                    var sac = new Huffman?[ns];
                    for (int i = 0; i < ns; i++)
                    {
                        int id = seg[1 + (2 * i)];
                        sc[i] = comps.FirstOrDefault(c => c.Id == id) ?? throw new InvalidDataException("scan component");
                        sdc[i] = dc[seg[2 + (2 * i)] >> 4];
                        sac[i] = ac[seg[2 + (2 * i)] & 15];
                        sc[i].Quant ??= quant[sc[i].Tq] ?? throw new InvalidDataException("quantization table");
                    }

                    int ss = seg[1 + (2 * ns)], se = seg[2 + (2 * ns)], ah = seg[3 + (2 * ns)] >> 4, al = seg[3 + (2 * ns)] & 15;
                    if (!progressive)
                    {
                        ss = 0;
                        se = 63;
                        ah = al = 0;
                    }

                    var bits = new Bits(d, segEnd);
                    Scan(bits, sc, sdc, sac, ss, se, ah, al, progressive, restart, mcusX, mcusY, width, height, hmax, vmax);
                    foreach (Component c in sc)
                    {
                        for (int k = ss; k <= se; k++)
                        {
                            c.CoefBits[k] = al;
                        }
                    }

                    pos = bits.End();
                    continue;
                }
            }

            pos = segEnd;
        }

        if (!frame)
        {
            return null;
        }

        // libjpeg's jpeg_color_space for three components (jdapimin default_decompress_parms): YCbCr unless an Adobe
        // marker says transform 0 or, without JFIF / Adobe, the component ids spell R G B.
        if (comps.Length == 3)
        {
            bool rgb = jfif ? false
                : adobe ? adobeTransform == 0
                : comps[0].Id == 'R' && comps[1].Id == 'G' && comps[2].Id == 'B';
            if (rgb)
            {
                return null;
            }
        }

        Component y = comps[0];
        if (y.H != hmax || y.V != vmax || y.Quant is null)
        {
            return null;
        }

        if (progressive && y.CoefBits.Any(b => b != 0))
        {
            return null;   // libjpeg's block smoothing would apply (decompress_smooth_data)
        }

        var img = new GrayImage(width, height);
        Span<byte> block = stackalloc byte[64];
        Span<int> ws = stackalloc int[64];
        int bw = (width + 7) / 8, bh = (height + 7) / 8;
        for (int by = 0; by < bh; by++)
        {
            for (int bx = 0; bx < bw; bx++)
            {
                IdctIslow(y.Coef.AsSpan(((by * y.BlocksW) + bx) * 64, 64), y.Quant, ws, block);
                int rows = Math.Min(8, height - (by * 8)), cols = Math.Min(8, width - (bx * 8));
                for (int r = 0; r < rows; r++)
                {
                    block.Slice(r * 8, cols).CopyTo(img.Pixels.AsSpan(((by * 8) + r) * width + (bx * 8), cols));
                }
            }
        }

        return Orient(img, orientation);
    }

    private static void Scan(Bits bits, Component[] sc, Huffman?[] sdc, Huffman?[] sac, int ss, int se, int ah, int al,
        bool progressive, int restart, int mcusX, int mcusY, int width, int height, int hmax, int vmax)
    {
        foreach (Component c in sc)
        {
            c.Pred = 0;
        }

        int eobrun = 0;
        int todo = restart;

        void Block(Component c, Huffman? dct, Huffman? act, int bx, int by)
        {
            Span<short> b = c.Coef.AsSpan(((by * c.BlocksW) + bx) * 64, 64);
            if (!progressive)
            {
                int t = bits.Decode(dct!);
                c.Pred += Extend(bits.Get(t), t);
                b[0] = (short)c.Pred;
                for (int k = 1; k < 64; k++)
                {
                    int rs = bits.Decode(act!);
                    int r = rs >> 4, s = rs & 15;
                    if (s != 0)
                    {
                        k += r;
                        b[Natural[k]] = (short)Extend(bits.Get(s), s);
                    }
                    else if (r == 15)
                    {
                        k += 15;
                    }
                    else
                    {
                        break;
                    }
                }

                return;
            }

            if (ss == 0)
            {
                if (ah == 0)
                {
                    int t = bits.Decode(dct!);
                    c.Pred += Extend(bits.Get(t), t);
                    b[0] = (short)(c.Pred << al);
                }
                else if (bits.Bit() != 0)
                {
                    b[0] |= (short)(1 << al);
                }

                return;
            }

            if (ah == 0)
            {
                if (eobrun > 0)
                {
                    eobrun--;
                    return;
                }

                for (int k = ss; k <= se; k++)
                {
                    int rs = bits.Decode(act!);
                    int r = rs >> 4, s = rs & 15;
                    if (s != 0)
                    {
                        k += r;
                        b[Natural[k]] = (short)(Extend(bits.Get(s), s) << al);
                    }
                    else if (r == 15)
                    {
                        k += 15;
                    }
                    else
                    {
                        eobrun = 1 << r;
                        if (r != 0)
                        {
                            eobrun += bits.Get(r);
                        }

                        eobrun--;
                        break;
                    }
                }

                return;
            }

            // AC refinement (jdphuff.c: decode_mcu_AC_refine)
            int p1 = 1 << al, m1 = -1 << al;
            int kk = ss;
            if (eobrun == 0)
            {
                for (; kk <= se; kk++)
                {
                    int rs = bits.Decode(act!);
                    int r = rs >> 4, s = rs & 15;
                    if (s != 0)
                    {
                        s = bits.Bit() != 0 ? p1 : m1;
                    }
                    else if (r != 15)
                    {
                        eobrun = 1 << r;
                        if (r != 0)
                        {
                            eobrun += bits.Get(r);
                        }

                        break;
                    }

                    do
                    {
                        ref short coef = ref b[Natural[kk]];
                        if (coef != 0)
                        {
                            if (bits.Bit() != 0 && (coef & p1) == 0)
                            {
                                coef += (short)(coef >= 0 ? p1 : m1);
                            }
                        }
                        else if (--r < 0)
                        {
                            break;
                        }

                        kk++;
                    }
                    while (kk <= se);

                    if (s != 0)
                    {
                        b[Natural[kk]] = (short)s;
                    }
                }
            }

            if (eobrun > 0)
            {
                for (; kk <= se; kk++)
                {
                    ref short coef = ref b[Natural[kk]];
                    if (coef != 0 && bits.Bit() != 0 && (coef & p1) == 0)
                    {
                        coef += (short)(coef >= 0 ? p1 : m1);
                    }
                }

                eobrun--;
            }
        }

        void Restart()
        {
            if (restart == 0)
            {
                return;
            }

            if (todo == 0)
            {
                bits.Restart();
                foreach (Component c in sc)
                {
                    c.Pred = 0;
                }

                eobrun = 0;
                todo = restart;
            }

            todo--;
        }

        if (sc.Length == 1)
        {
            Component c = sc[0];
            int cw = (width * c.H + hmax - 1) / hmax, ch = (height * c.V + vmax - 1) / vmax;
            int bw = (cw + 7) / 8, bh = (ch + 7) / 8;
            for (int by = 0; by < bh; by++)
            {
                for (int bx = 0; bx < bw; bx++)
                {
                    Restart();
                    Block(c, sdc[0], sac[0], bx, by);
                }
            }

            return;
        }

        for (int my = 0; my < mcusY; my++)
        {
            for (int mx = 0; mx < mcusX; mx++)
            {
                Restart();
                for (int i = 0; i < sc.Length; i++)
                {
                    Component c = sc[i];
                    for (int v = 0; v < c.V; v++)
                    {
                        for (int h = 0; h < c.H; h++)
                        {
                            Block(c, sdc[i], sac[i], (mx * c.H) + h, (my * c.V) + v);
                        }
                    }
                }
            }
        }
    }

    /// <summary>libjpeg's post-IDCT range limit: the centred sample masked to 10 bits, then clamped (with wrap-around).</summary>
    private static byte Limit(long x)
    {
        int v = (int)x & 1023;
        return (byte)(v < 128 ? v + 128 : v < 512 ? 255 : v < 896 ? 0 : v - 896);
    }

    private static long Descale(long x, int n) => (x + (1L << (n - 1))) >> n;

    /// <summary>Port of libjpeg-turbo's <c>jidctint.c: jpeg_idct_islow</c> (8×8, CONST_BITS 13, PASS1_BITS 2).</summary>
    private static void IdctIslow(ReadOnlySpan<short> coef, int[] q, Span<int> ws, Span<byte> output)
    {
        for (int c = 0; c < 8; c++)
        {
            if (coef[8 + c] == 0 && coef[16 + c] == 0 && coef[24 + c] == 0 && coef[32 + c] == 0
                && coef[40 + c] == 0 && coef[48 + c] == 0 && coef[56 + c] == 0)
            {
                int dcval = coef[c] * q[c] << Pass1Bits;
                for (int r = 0; r < 8; r++)
                {
                    ws[(r * 8) + c] = dcval;
                }

                continue;
            }

            long z2 = coef[16 + c] * q[16 + c], z3 = coef[48 + c] * q[48 + c];
            long z1 = (z2 + z3) * Fix0541196100;
            long tmp2 = z1 + (z3 * -Fix1847759065);
            long tmp3 = z1 + (z2 * Fix0765366865);
            z2 = coef[c] * q[c];
            z3 = coef[32 + c] * q[32 + c];
            long tmp0 = (z2 + z3) << ConstBits;
            long tmp1 = (z2 - z3) << ConstBits;
            long tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;

            tmp0 = coef[56 + c] * q[56 + c];
            tmp1 = coef[40 + c] * q[40 + c];
            tmp2 = coef[24 + c] * q[24 + c];
            tmp3 = coef[8 + c] * q[8 + c];
            Odd(ref tmp0, ref tmp1, ref tmp2, ref tmp3);

            const int n = ConstBits - Pass1Bits;
            ws[c] = (int)Descale(tmp10 + tmp3, n);
            ws[56 + c] = (int)Descale(tmp10 - tmp3, n);
            ws[8 + c] = (int)Descale(tmp11 + tmp2, n);
            ws[48 + c] = (int)Descale(tmp11 - tmp2, n);
            ws[16 + c] = (int)Descale(tmp12 + tmp1, n);
            ws[40 + c] = (int)Descale(tmp12 - tmp1, n);
            ws[24 + c] = (int)Descale(tmp13 + tmp0, n);
            ws[32 + c] = (int)Descale(tmp13 - tmp0, n);
        }

        for (int r = 0; r < 8; r++)
        {
            Span<int> w = ws.Slice(r * 8, 8);
            Span<byte> o = output.Slice(r * 8, 8);
            if (w[1] == 0 && w[2] == 0 && w[3] == 0 && w[4] == 0 && w[5] == 0 && w[6] == 0 && w[7] == 0)
            {
                o.Fill(Limit(Descale(w[0], Pass1Bits + 3)));
                continue;
            }

            long z2 = w[2], z3 = w[6];
            long z1 = (z2 + z3) * Fix0541196100;
            long tmp2 = z1 + (z3 * -Fix1847759065);
            long tmp3 = z1 + (z2 * Fix0765366865);
            long tmp0 = ((long)w[0] + w[4]) << ConstBits;
            long tmp1 = ((long)w[0] - w[4]) << ConstBits;
            long tmp10 = tmp0 + tmp3, tmp13 = tmp0 - tmp3, tmp11 = tmp1 + tmp2, tmp12 = tmp1 - tmp2;

            tmp0 = w[7];
            tmp1 = w[5];
            tmp2 = w[3];
            tmp3 = w[1];
            Odd(ref tmp0, ref tmp1, ref tmp2, ref tmp3);

            const int n = ConstBits + Pass1Bits + 3;
            o[0] = Limit(Descale(tmp10 + tmp3, n));
            o[7] = Limit(Descale(tmp10 - tmp3, n));
            o[1] = Limit(Descale(tmp11 + tmp2, n));
            o[6] = Limit(Descale(tmp11 - tmp2, n));
            o[2] = Limit(Descale(tmp12 + tmp1, n));
            o[5] = Limit(Descale(tmp12 - tmp1, n));
            o[3] = Limit(Descale(tmp13 + tmp0, n));
            o[4] = Limit(Descale(tmp13 - tmp0, n));
        }
    }

    private static void Odd(ref long tmp0, ref long tmp1, ref long tmp2, ref long tmp3)
    {
        long z1 = tmp0 + tmp3, z2 = tmp1 + tmp2, z3 = tmp0 + tmp2, z4 = tmp1 + tmp3;
        long z5 = (z3 + z4) * Fix1175875602;
        tmp0 *= Fix0298631336;
        tmp1 *= Fix2053119869;
        tmp2 *= Fix3072711026;
        tmp3 *= Fix1501321110;
        z1 *= -Fix0899976223;
        z2 *= -Fix2562915447;
        z3 *= -Fix1961570560;
        z4 *= -Fix0390180644;
        z3 += z5;
        z4 += z5;
        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;
    }

    /// <summary>The EXIF orientation tag (0x0112) of IFD0, 1 when absent.</summary>
    private static int ExifOrientation(ReadOnlySpan<byte> tiff)
    {
        if (tiff.Length < 8)
        {
            return 1;
        }

        bool le = tiff[0] == 'I' && tiff[1] == 'I';
        if (!le && !(tiff[0] == 'M' && tiff[1] == 'M'))
        {
            return 1;
        }

        int ifd = (int)(le ? BinaryPrimitives.ReadUInt32LittleEndian(tiff[4..]) : BinaryPrimitives.ReadUInt32BigEndian(tiff[4..]));
        if (ifd < 8 || ifd + 2 > tiff.Length)
        {
            return 1;
        }

        int n = U16(tiff, ifd, le);
        for (int i = 0; i < n && ifd + 2 + (12 * i) + 12 <= tiff.Length; i++)
        {
            int e = ifd + 2 + (12 * i);
            if (U16(tiff, e, le) == 0x0112)
            {
                int v = U16(tiff, e + 8, le);
                return v is >= 1 and <= 8 ? v : 1;
            }
        }

        return 1;
    }

    private static int U16(ReadOnlySpan<byte> b, int o, bool le) =>
        le ? BinaryPrimitives.ReadUInt16LittleEndian(b[o..]) : BinaryPrimitives.ReadUInt16BigEndian(b[o..]);

    /// <summary>OpenCV's <c>ApplyExifOrientation</c> (2 flip x, 3 flip both, 4 flip y, 5 transpose, 6 transpose + flip x,
    /// 7 transpose + flip both, 8 transpose + flip y).</summary>
    private static GrayImage Orient(GrayImage src, int orientation)
    {
        if (orientation == 1)
        {
            return src;
        }

        bool transpose = orientation >= 5;
        bool flipX = orientation is 2 or 3 or 6 or 7, flipY = orientation is 3 or 4 or 7 or 8;
        int w = transpose ? src.Height : src.Width, h = transpose ? src.Width : src.Height;
        var dst = new GrayImage(w, h);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                int sx = flipX ? w - 1 - x : x, sy = flipY ? h - 1 - y : y;
                dst.Pixels[(y * w) + x] = transpose ? src.Pixels[(sx * src.Width) + sy] : src.Pixels[(sy * src.Width) + sx];
            }
        }

        return dst;
    }
}
