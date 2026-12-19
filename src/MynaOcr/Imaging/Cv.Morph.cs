namespace MynaOcr.Imaging;

/// <summary>Morphological operations of <see cref="Cv.MorphologyEx"/>.</summary>
public enum MorphOp
{
    /// <summary><c>cv2.MORPH_ERODE</c>.</summary>
    Erode,

    /// <summary><c>cv2.MORPH_DILATE</c>.</summary>
    Dilate,

    /// <summary><c>cv2.MORPH_OPEN</c>: erode, then dilate.</summary>
    Open,

    /// <summary><c>cv2.MORPH_CLOSE</c>: dilate, then erode.</summary>
    Close,
}

public static partial class Cv
{
    /// <summary>
    /// <c>cv2.erode(src, ones((kh, kw)), anchor=(ax, ay))</c> — every rectangular structuring element
    /// (<c>getStructuringElement(MORPH_RECT, (kw, kh))</c>, <c>np.ones</c>) with the default border, which never wins:
    /// <c>dst(x, y) = min src(x + i − ax, y + j − ay)</c> over the kernel's positions inside the image. An anchor of −1
    /// is the kernel's centre (<c>k / 2</c>).
    /// </summary>
    public static GrayImage Erode(GrayImage src, int kw, int kh, int ax = -1, int ay = -1) => Morph(src, kw, kh, ax, ay, dilate: false);

    /// <summary><c>cv2.dilate(src, ones((kh, kw)), anchor=(ax, ay))</c>: the maximum, as <see cref="Erode"/>.</summary>
    public static GrayImage Dilate(GrayImage src, int kw, int kh, int ax = -1, int ay = -1) => Morph(src, kw, kh, ax, ay, dilate: true);

    /// <summary><c>cv2.morphologyEx(src, op, getStructuringElement(MORPH_RECT, (kw, kh)))</c>.</summary>
    public static GrayImage MorphologyEx(GrayImage src, MorphOp op, int kw, int kh) => op switch
    {
        MorphOp.Erode => Erode(src, kw, kh),
        MorphOp.Dilate => Dilate(src, kw, kh),
        MorphOp.Open => Dilate(Erode(src, kw, kh), kw, kh),
        _ => Erode(Dilate(src, kw, kh), kw, kh),
    };

    private static GrayImage Morph(GrayImage src, int kw, int kh, int ax, int ay, bool dilate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kw);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kh);
        ax = ax < 0 ? kw / 2 : ax;
        ay = ay < 0 ? kh / 2 : ay;
        int w = src.Width, h = src.Height;
        if (kw * kh == 1 || w == 0 || h == 0)
        {
            return src.Clone();
        }

        byte neutral = dilate ? (byte)0 : (byte)255;
        GrayImage tmp;
        if (kw == 1)
        {
            tmp = src;
        }
        else
        {
            tmp = new GrayImage(w, h);
            int n = w;
            var line = new byte[n + kw];
            var g = new byte[n + kw];
            var hb = new byte[n + kw];

            // Rows: window [x − ax, x − ax + kw).
            for (int y = 0; y < h; y++)
            {
                Filter1D(src.Pixels.AsSpan(y * w, w), tmp.Pixels.AsSpan(y * w, w), kw, ax, dilate, neutral, line, g, hb);
            }
        }

        return kh == 1 ? (ReferenceEquals(tmp, src) ? src.Clone() : tmp) : FilterColumns(tmp, kh, ay, dilate, neutral);
    }

    /// <summary>
    /// The column pass of <see cref="Morph"/>: the same van Herk / Gil-Werman running extremum as <see cref="Filter1D"/>,
    /// over whole rows at a time (vector min / max), window <c>[y − a, y − a + k)</c>, rows outside reading
    /// <paramref name="neutral"/>.
    /// </summary>
    private static GrayImage FilterColumns(GrayImage src, int k, int a, bool max, byte neutral)
    {
        int w = src.Width, h = src.Height;
        int len = h + k - 1;
        var g = new byte[(long)len * w];
        var hb = new byte[(long)len * w];
        ReadOnlySpan<byte> Row(int p) => p - a >= 0 && p - a < h ? src.Pixels.AsSpan((p - a) * w, w) : default;
        var neutralRow = new byte[w];
        neutralRow.AsSpan().Fill(neutral);
        for (int p = 0; p < len; p++)
        {
            ReadOnlySpan<byte> r = Row(p);
            if (r.IsEmpty) r = neutralRow;
            Span<byte> d = g.AsSpan(p * w, w);
            if (p % k == 0) r.CopyTo(d);
            else Combine(g.AsSpan((p - 1) * w, w), r, d, max);
        }

        for (int p = len - 1; p >= 0; p--)
        {
            ReadOnlySpan<byte> r = Row(p);
            if (r.IsEmpty) r = neutralRow;
            Span<byte> d = hb.AsSpan(p * w, w);
            if (p % k == k - 1 || p == len - 1) r.CopyTo(d);
            else Combine(hb.AsSpan((p + 1) * w, w), r, d, max);
        }

        var dst = new GrayImage(w, h);
        for (int y = 0; y < h; y++) Combine(hb.AsSpan(y * w, w), g.AsSpan((y + k - 1) * w, w), dst.Pixels.AsSpan(y * w, w), max);
        return dst;
    }

    private static void Combine(ReadOnlySpan<byte> x, ReadOnlySpan<byte> y, Span<byte> d, bool max)
    {
        if (max) System.Numerics.Tensors.TensorPrimitives.Max(x, y, d);
        else System.Numerics.Tensors.TensorPrimitives.Min(x, y, d);
    }

    /// <summary>
    /// A running minimum or maximum over the window <c>[i − a, i − a + k)</c> (van Herk / Gil-Werman: block prefix
    /// and suffix extrema), positions outside the signal reading <paramref name="neutral"/>.
    /// </summary>
    private static void Filter1D(ReadOnlySpan<byte> src, Span<byte> dst, int k, int a, bool max, byte neutral, byte[] line, byte[] g, byte[] hb)
    {
        int n = src.Length;
        if (k == 1)
        {
            src.CopyTo(dst);
            return;
        }

        // padded[p] = src[p − a] for p in [0, n + k − 1).
        int len = n + k - 1;
        if (line.Length < len)
        {
            throw new InvalidOperationException("scratch too small");
        }

        line.AsSpan(0, len).Fill(neutral);
        src.CopyTo(line.AsSpan(a, n));
        for (int b0 = 0; b0 < len; b0 += k)
        {
            int b1 = Math.Min(len, b0 + k);
            byte acc = line[b0];
            g[b0] = acc;
            for (int i = b0 + 1; i < b1; i++) g[i] = acc = Pick(acc, line[i], max);
            acc = line[b1 - 1];
            hb[b1 - 1] = acc;
            for (int i = b1 - 2; i >= b0; i--) hb[i] = acc = Pick(acc, line[i], max);
        }

        // Window [i, i + k) of the padded line: suffix of i's block, prefix of the next block's part.
        for (int i = 0; i < n; i++)
        {
            int e = i + k - 1;
            dst[i] = Pick(hb[i], g[e], max);
        }
    }

    private static byte Pick(byte x, byte y, bool max) => max ? (x > y ? x : y) : (x < y ? x : y);
}
