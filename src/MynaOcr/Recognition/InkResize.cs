namespace MynaOcr;

/// <summary>
/// <c>cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)</c> on a float32 crop, as the Python reference's
/// OpenCV computes it: opencv-python runs this resize through Intel IPP, whose float linear kernel is not OpenCV's
/// own. Measured against it (400 crops of 1-1300 columns, 32 -> 48 rows, random, sparse and 8-bit-valued ink: every
/// value equal): source coordinates in double, <c>(d + 0.5) · (in / out) − 0.5</c>, the fraction rounded to float32,
/// clamped at both borders with fraction 0, and each pass a fused lerp <c>fma(v1 − v0, f, v0)</c>, columns first.
/// </summary>
internal static class InkResize
{
    private static (int[] S0, int[] S1, float[] F) Coefficients(int nIn, int nOut)
    {
        var s0 = new int[nOut];
        var s1 = new int[nOut];
        var f = new float[nOut];
        double scale = (double)nIn / nOut;
        for (int d = 0; d < nOut; d++)
        {
            double fx = (d + 0.5) * scale - 0.5;
            double s = Math.Floor(fx);
            float fr = (float)(fx - s);
            int si = (int)s;
            if (si < 0) { si = 0; fr = 0; }
            if (si >= nIn - 1) { si = nIn - 1; fr = 0; }
            s0[d] = si;
            s1[d] = Math.Min(si + 1, nIn - 1);
            f[d] = fr;
        }

        return (s0, s1, f);
    }

    /// <summary>The crop resized to <paramref name="width"/> × <paramref name="height"/>.</summary>
    public static InkCrop Linear(InkCrop src, int width, int height)
    {
        var (x0, x1, fx) = Coefficients(src.Width, width);
        var (y0, y1, fy) = Coefficients(src.Height, height);
        var tmp = new float[src.Height * width];
        for (int r = 0; r < src.Height; r++)
        {
            ReadOnlySpan<float> row = src.Row(r);
            Span<float> o = tmp.AsSpan(r * width, width);
            for (int d = 0; d < width; d++)
            {
                float v0 = row[x0[d]], v1 = row[x1[d]];
                o[d] = MathF.FusedMultiplyAdd(v1 - v0, fx[d], v0);
            }
        }

        var outp = new float[height * width];
        for (int d = 0; d < height; d++)
        {
            ReadOnlySpan<float> a = tmp.AsSpan(y0[d] * width, width), b = tmp.AsSpan(y1[d] * width, width);
            Span<float> o = outp.AsSpan(d * width, width);
            float f = fy[d];
            for (int x = 0; x < width; x++) o[x] = MathF.FusedMultiplyAdd(b[x] - a[x], f, a[x]);
        }

        return new InkCrop(width, height, outp);
    }
}
