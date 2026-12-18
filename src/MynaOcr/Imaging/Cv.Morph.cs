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
        var tmp = new GrayImage(w, h);
        int n = Math.Max(w, h);
        var line = new byte[n + kw + kh];
        var outLine = new byte[n];
        var g = new byte[n + kw + kh];
        var hb = new byte[n + kw + kh];

        // Rows: window [x − ax, x − ax + kw).
        for (int y = 0; y < h; y++)
        {
            Filter1D(src.Pixels.AsSpan(y * w, w), tmp.Pixels.AsSpan(y * w, w), kw, ax, dilate, neutral, line, g, hb);
        }

        var dst = new GrayImage(w, h);
        var col = new byte[h];
        var colOut = new byte[h];
        for (int x = 0; x < w; x++)
        {
            for (int y = 0; y < h; y++)
            {
                col[y] = tmp.Pixels[(y * w) + x];
            }

            Filter1D(col, colOut, kh, ay, dilate, neutral, line, g, hb);
            for (int y = 0; y < h; y++)
            {
                dst.Pixels[(y * w) + x] = colOut[y];
            }
        }

        return dst;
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
        for (int i = 0; i < len; i++)
        {
            g[i] = i % k == 0 ? line[i] : Pick(g[i - 1], line[i], max);
        }

        for (int i = len - 1; i >= 0; i--)
        {
            hb[i] = (i % k == k - 1) || i == len - 1 ? line[i] : Pick(hb[i + 1], line[i], max);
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
