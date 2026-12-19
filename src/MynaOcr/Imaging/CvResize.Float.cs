namespace MynaOcr.Imaging;

/// <summary>
/// <c>cv::resize</c> on float32 single-channel images (<c>crop.resize</c>, <c>refine.refine_crop</c>, the recognizer's
/// taller crops), reproducing what the OpenCV 4.14 wheel computes:
/// <list type="bullet">
/// <item><c>INTER_LINEAR</c> goes to Intel IPP (the wheel's HAL takes float linear resizes; only 8-bit linear and the
/// "super-sampling" area mode are refused as inexact). IPP's kernel, found by testing hypotheses against the wheel and
/// pinned by the imaging fixtures: source coordinate <c>(d + 0.5)·(n_in / n_out) − 0.5</c> in double, clamped to
/// <c>[0, n_in − 1]</c>; weight = its fractional part narrowed to float; each lerp is <c>fma(t, b − a, a)</c>; the
/// horizontal pass over every source row first, then the vertical one. A source with one row or one column is refused
/// by IPP and takes OpenCV's own generic path.</item>
/// <item><c>INTER_AREA</c> is OpenCV's own: <c>resizeArea_&lt;float, float&gt;</c> (coverage tables) for a non-integer
/// shrink, <c>resizeAreaFast_&lt;float&gt;</c> for an integer one, and the linear kernel with area-style coefficients
/// when either side grows.</item>
/// </list>
/// </summary>
public static partial class CvResize
{
    /// <summary><c>cv2.resize(src, (width, height), interpolation=…)</c> for a float32 image.</summary>
    public static FloatImage Resize(FloatImage src, int width, int height, Interpolation interpolation)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if (src.Width == 0 || src.Height == 0)
        {
            throw new ArgumentException("empty source image", nameof(src));
        }

        if (width == src.Width && height == src.Height)
        {
            return src.Clone();
        }

        var dst = new FloatImage(width, height);
        double invScaleX = (double)width / src.Width;
        double invScaleY = (double)height / src.Height;
        if (interpolation == Interpolation.Linear && src.Width >= 2 && src.Height >= 2)
        {
            IppLinear(src, dst);
            return dst;
        }

        double scaleX = 1.0 / invScaleX, scaleY = 1.0 / invScaleY;
        int iscaleX = RoundInt(scaleX), iscaleY = RoundInt(scaleY);
        const double DblEpsilon = 2.220446049250313e-16;
        bool areaFast = Math.Abs(scaleX - iscaleX) < DblEpsilon && Math.Abs(scaleY - iscaleY) < DblEpsilon;
        if (interpolation == Interpolation.Linear && areaFast && iscaleX == 2 && iscaleY == 2)
        {
            interpolation = Interpolation.Area;
        }

        if (interpolation == Interpolation.Area && scaleX >= 1 && scaleY >= 1)
        {
            if (areaFast)
            {
                AreaFastFloat(src, dst, iscaleX, iscaleY);
            }
            else
            {
                AreaFloat(src, dst, scaleX, scaleY);
            }

            return dst;
        }

        GenericLinearFloat(src, dst, scaleX, scaleY, invScaleX, invScaleY, interpolation == Interpolation.Area);
        return dst;
    }

    /// <summary>IPP's float bilinear resize (see the class remarks).</summary>
    private static void IppLinear(FloatImage src, FloatImage dst)
    {
        int sw = src.Width, sh = src.Height, dw = dst.Width, dh = dst.Height;
        (int[] x0, int[] x1, float[] fx) = IppCoords(dw, sw);
        (int[] y0, int[] y1, float[] fy) = IppCoords(dh, sh);
        float[] s = src.Data, d = dst.Data;

        // Horizontal pass over the source rows the output needs.
        var need = new bool[sh];
        for (int y = 0; y < dh; y++)
        {
            need[y0[y]] = true;
            need[y1[y]] = true;
        }

        float[] tmp = System.Buffers.ArrayPool<float>.Shared.Rent(sh * dw);
        try
        {
            for (int r = 0; r < sh; r++)
            {
                if (!need[r])
                {
                    continue;
                }

                ReadOnlySpan<float> row = s.AsSpan(r * sw, sw);
                Span<float> t = tmp.AsSpan(r * dw, dw);
                for (int x = 0; x < dw; x++)
                {
                    float a = row[x0[x]];
                    t[x] = MathF.FusedMultiplyAdd(fx[x], row[x1[x]] - a, a);
                }
            }

            for (int y = 0; y < dh; y++)
            {
                ReadOnlySpan<float> ta = tmp.AsSpan(y0[y] * dw, dw), tb = tmp.AsSpan(y1[y] * dw, dw);
                Span<float> o = d.AsSpan(y * dw, dw);
                float f = fy[y];
                for (int x = 0; x < dw; x++)
                {
                    float a = ta[x];
                    o[x] = MathF.FusedMultiplyAdd(f, tb[x] - a, a);
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(tmp);
        }
    }

    private static (int[] I0, int[] I1, float[] F) IppCoords(int nOut, int nIn)
    {
        var i0 = new int[nOut];
        var i1 = new int[nOut];
        var f = new float[nOut];
        double s = (double)nIn / nOut;
        for (int d = 0; d < nOut; d++)
        {
            double v = ((d + 0.5) * s) - 0.5;
            v = Math.Clamp(v, 0.0, nIn - 1);
            int i = Math.Min((int)Math.Floor(v), nIn - 1);
            i0[d] = i;
            i1[d] = Math.Min(i + 1, nIn - 1);
            f[d] = (float)(v - i);
        }

        return (i0, i1, f);
    }

    /// <summary>OpenCV's <c>resizeGeneric_</c> with <c>HResizeLinear&lt;float&gt;</c> / <c>VResizeLinear&lt;float&gt;</c>.</summary>
    private static void GenericLinearFloat(FloatImage src, FloatImage dst, double scaleX, double scaleY, double invScaleX, double invScaleY, bool areaMode)
    {
        int sw = src.Width, sh = src.Height, dw = dst.Width, dh = dst.Height;
        var xofs = new int[dw];
        var alpha = new float[dw * 2];
        int xmax = dw;
        for (int dx = 0; dx < dw; dx++)
        {
            float fx;
            int sx;
            if (!areaMode)
            {
                fx = (float)(((dx + 0.5) * scaleX) - 0.5);
                sx = (int)MathF.Floor(fx);
                fx -= sx;
            }
            else
            {
                sx = (int)Math.Floor(dx * scaleX);
                fx = (float)((dx + 1) - ((sx + 1) * invScaleX));
                fx = fx <= 0 ? 0f : fx - MathF.Floor(fx);
            }

            if (sx < 0)
            {
                fx = 0;
                sx = 0;
            }

            if (sx + 1 >= sw)
            {
                xmax = Math.Min(xmax, dx);
                if (sx >= sw - 1)
                {
                    fx = 0;
                    sx = sw - 1;
                }
            }

            xofs[dx] = sx;
            alpha[dx * 2] = 1f - fx;
            alpha[(dx * 2) + 1] = fx;
        }

        var yofs = new int[dh];
        var beta = new float[dh * 2];
        for (int dy = 0; dy < dh; dy++)
        {
            float fy;
            int sy;
            if (!areaMode)
            {
                fy = (float)(((dy + 0.5) * scaleY) - 0.5);
                sy = (int)MathF.Floor(fy);
                fy -= sy;
            }
            else
            {
                sy = (int)Math.Floor(dy * scaleY);
                fy = (float)((dy + 1) - ((sy + 1) * invScaleY));
                fy = fy <= 0 ? 0f : fy - MathF.Floor(fy);
            }

            yofs[dy] = sy;
            beta[dy * 2] = 1f - fy;
            beta[(dy * 2) + 1] = fy;
        }

        float[] s = src.Data, d = dst.Data;
        var row0 = new float[dw];
        var row1 = new float[dw];
        for (int dy = 0; dy < dh; dy++)
        {
            int r0 = Clip(yofs[dy], sh), r1 = Clip(yofs[dy] + 1, sh);
            HResizeFloat(s.AsSpan(r0 * sw, sw), row0, xofs, alpha, xmax);
            HResizeFloat(s.AsSpan(r1 * sw, sw), row1, xofs, alpha, xmax);
            float b0 = beta[dy * 2], b1 = beta[(dy * 2) + 1];
            Span<float> o = d.AsSpan(dy * dw, dw);
            for (int x = 0; x < dw; x++)
            {
                float p = row0[x] * b0;
                float q = row1[x] * b1;
                o[x] = p + q;
            }
        }
    }

    private static void HResizeFloat(ReadOnlySpan<float> s, float[] d, int[] xofs, float[] alpha, int xmax)
    {
        int dx = 0;
        for (; dx < xmax; dx++)
        {
            int sx = xofs[dx];
            float p = s[sx] * alpha[dx * 2];
            float q = s[sx + 1] * alpha[(dx * 2) + 1];
            d[dx] = p + q;
        }

        for (; dx < d.Length; dx++)
        {
            d[dx] = s[xofs[dx]];
        }
    }

    /// <summary>OpenCV's <c>ResizeArea_Invoker&lt;float, float&gt;</c>: coverage-weighted sums, accumulated in table order.</summary>
    private static void AreaFloat(FloatImage src, FloatImage dst, double scaleX, double scaleY)
    {
        Decimate[] xtab = AreaTable(src.Width, dst.Width, scaleX).ToArray();
        Decimate[] ytab = AreaTable(src.Height, dst.Height, scaleY).ToArray();
        int sw = src.Width, dw = dst.Width;
        float[] s = src.Data, d = dst.Data;
        var buf = new float[dw];
        var sum = new float[dw];
        int prevDy = ytab.Length > 0 ? ytab[0].Di : 0;
        for (int j = 0; j < ytab.Length; j++)
        {
            float beta = ytab[j].Alpha;
            int dy = ytab[j].Di;
            ReadOnlySpan<float> row = s.AsSpan(ytab[j].Si * sw, sw);
            Array.Clear(buf);
            foreach (Decimate t in xtab)
            {
                buf[t.Di] += row[t.Si] * t.Alpha;
            }

            if (dy != prevDy)
            {
                sum.AsSpan().CopyTo(d.AsSpan(prevDy * dw, dw));
                for (int x = 0; x < dw; x++)
                {
                    sum[x] = beta * buf[x];
                }

                prevDy = dy;
            }
            else
            {
                for (int x = 0; x < dw; x++)
                {
                    float p = beta * buf[x];
                    sum[x] += p;
                }
            }
        }

        sum.AsSpan().CopyTo(d.AsSpan(prevDy * dw, dw));
    }

    /// <summary>OpenCV's <c>resizeAreaFast_&lt;float, float, ResizeAreaFastVec_SIMD_32f&gt;</c> (128-bit baseline).</summary>
    private static void AreaFastFloat(FloatImage src, FloatImage dst, int scx, int scy)
    {
        int sw = src.Width, sh = src.Height, dw = dst.Width, dh = dst.Height;
        int area = scx * scy;
        float scale = 1f / area;
        int dwidth1 = sw / scx;
        float[] s = src.Data, d = dst.Data;
        bool fast2 = scx == 2 && scy == 2;
        var ofs = new int[area];
        for (int sy = 0, k = 0; sy < scy; sy++)
        {
            for (int sx = 0; sx < scx; sx++)
            {
                ofs[k++] = (sy * sw) + sx;
            }
        }

        for (int dy = 0; dy < dh; dy++)
        {
            Span<float> row = d.AsSpan(dy * dw, dw);
            int sy0 = dy * scy;
            int w = sy0 + scy <= sh ? dwidth1 : 0;
            if (sy0 >= sh)
            {
                row.Clear();
                continue;
            }

            int dx = 0;
            if (fast2)
            {
                // The SIMD lanes, four outputs at a time: ((a00 + a01) + (a10 + a11)) · 0.25; the tail is scalar.
                dx = w >= 4 ? (w / 4) * 4 : 0;
                for (int x = 0; x < dx; x++)
                {
                    int i0 = (sy0 * sw) + (2 * x), i1 = i0 + sw;
                    float top = s[i0] + s[i0 + 1];
                    float bot = s[i1] + s[i1 + 1];
                    row[x] = (top + bot) * 0.25f;
                }
            }

            for (; dx < w; dx++)
            {
                int b = (sy0 * sw) + (dx * scx);
                float sum = 0;
                int k = 0;
                for (; k <= area - 4; k += 4)
                {
                    sum += s[b + ofs[k]] + s[b + ofs[k + 1]] + s[b + ofs[k + 2]] + s[b + ofs[k + 3]];
                }

                for (; k < area; k++)
                {
                    sum += s[b + ofs[k]];
                }

                row[dx] = sum * scale;
            }

            for (; dx < dw; dx++)
            {
                float sum = 0;
                int count = 0, sx0 = dx * scx;
                if (sx0 >= sw)
                {
                    row[dx] = 0;
                }

                for (int yy = 0; yy < scy && sy0 + yy < sh; yy++)
                {
                    for (int xx = 0; xx < scx && sx0 + xx < sw; xx++)
                    {
                        sum += s[((sy0 + yy) * sw) + sx0 + xx];
                        count++;
                    }
                }

                row[dx] = sum / count;
            }
        }
    }
}
