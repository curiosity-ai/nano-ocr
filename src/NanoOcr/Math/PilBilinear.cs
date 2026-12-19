namespace NanoOcr;

/// <summary>
/// Pillow's <c>Image.resize(size, Image.BILINEAR)</c> for an 8-bit grey (mode "L") image, byte-exact: a port of
/// <c>libImaging/Resample.c</c> (<c>precompute_coeffs</c>, <c>normalize_coeffs_8bpc</c>, <c>ImagingResampleHorizontal_8bpc</c>
/// / <c>Vertical_8bpc</c>). The triangle filter's support is scaled by <c>max(1, in/out)</c> (antialiased downscale), the
/// coefficients are rounded to Q22 half away from zero, the horizontal pass runs first and its uint8 result feeds the
/// vertical one. <c>mathv1.py</c> is the only user (the formula detector's page and the crop reader's input).
/// </summary>
internal static class PilBilinear
{
    private const int PrecisionBits = 32 - 8 - 2;

    /// <summary><c>np.asarray(Image.fromarray(src).resize((w, h), Image.BILINEAR))</c>.</summary>
    public static byte[] Resize(ReadOnlySpan<byte> src, int sw, int sh, int w, int h)
    {
        if (w == sw && h == sh) return src.ToArray();
        byte[] cur = src.ToArray();
        int cw = sw;
        if (w != sw)
        {
            int k = Coeffs(sw, w, out int[] bounds, out int[] kk);
            var o = new byte[w * sh];
            for (int y = 0; y < sh; y++)
            {
                int row = y * sw;
                for (int x = 0; x < w; x++)
                {
                    int xmin = bounds[2 * x], xmax = bounds[2 * x + 1];
                    int ss = 1 << (PrecisionBits - 1);
                    for (int t = 0; t < xmax; t++) ss += cur[row + xmin + t] * kk[x * k + t];
                    o[y * w + x] = Clip8(ss);
                }
            }

            cur = o;
            cw = w;
        }

        if (h != sh)
        {
            int k = Coeffs(sh, h, out int[] bounds, out int[] kk);
            var o = new byte[cw * h];
            for (int y = 0; y < h; y++)
            {
                int ymin = bounds[2 * y], ymax = bounds[2 * y + 1];
                for (int x = 0; x < cw; x++)
                {
                    int ss = 1 << (PrecisionBits - 1);
                    for (int t = 0; t < ymax; t++) ss += cur[(ymin + t) * cw + x] * kk[y * k + t];
                    o[y * cw + x] = Clip8(ss);
                }
            }

            cur = o;
        }

        return cur;
    }

    private static byte Clip8(int v) => v >= (1 << PrecisionBits << 8) ? (byte)255 : v <= 0 ? (byte)0 : (byte)(v >> PrecisionBits);

    /// <summary><c>precompute_coeffs</c> (bilinear, support 1) + <c>normalize_coeffs_8bpc</c>; -> taps per output.</summary>
    private static int Coeffs(int inSize, int outSize, out int[] bounds, out int[] kk)
    {
        double scale = (double)inSize / outSize;
        double filterscale = scale < 1.0 ? 1.0 : scale;
        double support = 1.0 * filterscale;
        int ksize = (int)System.Math.Ceiling(support) * 2 + 1;
        bounds = new int[outSize * 2];
        kk = new int[outSize * ksize];
        var pre = new double[ksize];
        for (int xx = 0; xx < outSize; xx++)
        {
            double center = 0 + (xx + 0.5) * scale;
            double ww = 0.0;
            double ss = 1.0 / filterscale;
            int xmin = (int)(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = (int)(center + support + 0.5);
            if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            int x;
            for (x = 0; x < xmax; x++)
            {
                double wv = Triangle((x + xmin - center + 0.5) * ss);
                pre[x] = wv;
                ww += wv;
            }

            for (x = 0; x < xmax; x++)
                if (ww != 0.0) pre[x] /= ww;
            for (; x < ksize; x++) pre[x] = 0;
            for (x = 0; x < ksize; x++)
                kk[xx * ksize + x] = pre[x] < 0 ? (int)(-0.5 + pre[x] * (1 << PrecisionBits)) : (int)(0.5 + pre[x] * (1 << PrecisionBits));
            bounds[2 * xx] = xmin;
            bounds[2 * xx + 1] = xmax;
        }

        return ksize;
    }

    private static double Triangle(double x)
    {
        if (x < 0.0) x = -x;
        return x < 1.0 ? 1.0 - x : 0.0;
    }
}
