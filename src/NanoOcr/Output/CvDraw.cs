namespace NanoOcr;

/// <summary>
/// The parts of OpenCV 4.x's <c>imgproc/src/drawing.cpp</c> that <c>export.overlay</c> uses, on a 3-channel 8-bit image
/// (BGR, row-major): <c>cv::rectangle</c> (LINE_8, any thickness: <c>PolyLine</c> → <c>ThickLine</c> →
/// <c>FillConvexPoly</c> / <c>Line2</c> / <c>Circle</c>) and <c>cv::putText</c> with <c>FONT_HERSHEY_SIMPLEX</c> and
/// <c>LINE_AA</c> (<c>LineAA</c>, <c>EllipseEx</c> / <c>ellipse2Poly</c> caps). Fixed-point arithmetic as in OpenCV
/// (XY_SHIFT 16); the code follows drawing.cpp function by function.
/// </summary>
internal sealed partial class CvDraw(byte[] img, int width, int height)
{
    public const int Line8 = 8, LineAA = 16;
    private const int XyShift = 16, XyOne = 1 << XyShift;
    private readonly int step = width * 3;

    private static readonly byte[] SlopeCorrTable =
    [
        181, 181, 181, 182, 182, 183, 184, 185, 187, 188, 190, 192, 194, 196, 198, 201,
        203, 206, 209, 211, 214, 218, 221, 224, 227, 231, 235, 238, 242, 246, 250, 254,
    ];

    private static readonly int[] FilterTable =
    [
        168, 177, 185, 194, 202, 210, 218, 224, 231, 236, 241, 246, 249, 252, 254, 254,
        254, 254, 252, 249, 246, 241, 236, 231, 224, 218, 210, 202, 194, 185, 177, 168,
        158, 149, 140, 131, 122, 114, 105, 97, 89, 82, 75, 68, 62, 56, 50, 45,
        40, 36, 32, 28, 25, 22, 19, 16, 14, 12, 11, 9, 8, 7, 5, 5,
    ];

    /// <summary><c>cvRound</c>: nearest, ties to even.</summary>
    private static long CvRound(double v) => (long)Math.Round(v, MidpointRounding.ToEven);

    private void HLine(long y, long xl, long xr, (byte B, byte G, byte R) c)
    {
        for (long x = xl; x <= xr; x++)
        {
            long o = y * step + x * 3;
            img[o] = c.B;
            img[o + 1] = c.G;
            img[o + 2] = c.R;
        }
    }

    private void Put(long x, long y, (byte B, byte G, byte R) c)
    {
        long o = y * step + x * 3;
        img[o] = c.B;
        img[o + 1] = c.G;
        img[o + 2] = c.R;
    }

    /// <summary><c>clipLine(Size2l, Point2l&amp;, Point2l&amp;)</c>.</summary>
    private static bool ClipLine(long w, long h, ref long x1, ref long y1, ref long x2, ref long y2)
    {
        long right = w - 1, bottom = h - 1;
        if (w <= 0 || h <= 0) return false;
        int c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0) + (y1 < 0 ? 4 : 0) + (y1 > bottom ? 8 : 0);
        int c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0) + (y2 < 0 ? 4 : 0) + (y2 > bottom ? 8 : 0);
        if ((c1 & c2) == 0 && (c1 | c2) != 0)
        {
            long a;
            if ((c1 & 12) != 0)
            {
                a = c1 < 8 ? 0 : bottom;
                x1 += (long)((double)(a - y1) * (x2 - x1) / (y2 - y1));
                y1 = a;
                c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0);
            }

            if ((c2 & 12) != 0)
            {
                a = c2 < 8 ? 0 : bottom;
                x2 += (long)((double)(a - y2) * (x2 - x1) / (y2 - y1));
                y2 = a;
                c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0);
            }

            if ((c1 & c2) == 0 && (c1 | c2) != 0)
            {
                if (c1 != 0)
                {
                    a = c1 == 1 ? 0 : right;
                    y1 += (long)((double)(a - x1) * (y2 - y1) / (x2 - x1));
                    x1 = a;
                    c1 = 0;
                }

                if (c2 != 0)
                {
                    a = c2 == 1 ? 0 : right;
                    y2 += (long)((double)(a - x2) * (y2 - y1) / (x2 - x1));
                    x2 = a;
                    c2 = 0;
                }
            }
        }

        return (c1 | c2) == 0;
    }

    /// <summary>
    /// <c>Line(img, pt1, pt2, color, 8)</c> (a <c>LineIterator</c> with 8-connectivity) for the horizontal and vertical
    /// segments a rectangle has.
    /// </summary>
    private void Line(long x1, long y1, long x2, long y2, (byte, byte, byte) c)
    {
        if (x1 != x2 && y1 != y2) throw new NotSupportedException("only axis-aligned thin lines are ported (cv::rectangle)");
        if (!ClipLine(width, height, ref x1, ref y1, ref x2, ref y2)) return;
        if (y1 == y2)
            for (long x = Math.Min(x1, x2); x <= Math.Max(x1, x2); x++) Put(x, y1, c);
        else
            for (long y = Math.Min(y1, y2); y <= Math.Max(y1, y2); y++) Put(x1, y, c);
    }

    /// <summary><c>Line2</c>: a thin line between fixed-point (XY_SHIFT) end points.</summary>
    private void Line2(long p1x, long p1y, long p2x, long p2y, (byte, byte, byte) c)
    {
        if (!ClipLine((long)width << XyShift, (long)height << XyShift, ref p1x, ref p1y, ref p2x, ref p2y)) return;
        long dx = p2x - p1x, dy = p2y - p1y;
        long j = dx < 0 ? -1 : 0, ax = (dx ^ j) - j;
        long i = dy < 0 ? -1 : 0, ay = (dy ^ i) - i;
        long xStep, yStep;
        int ecount;
        if (ax > ay)
        {
            dy = (dy ^ j) - j;
            p1x ^= p2x & j; p2x ^= p1x & j; p1x ^= p2x & j;
            p1y ^= p2y & j; p2y ^= p1y & j; p1y ^= p2y & j;
            xStep = XyOne;
            yStep = dy * (1L << XyShift) / (ax | 1);
            ecount = (int)((p2x - p1x) >> XyShift);
        }
        else
        {
            dx = (dx ^ i) - i;
            p1x ^= p2x & i; p2x ^= p1x & i; p1x ^= p2x & i;
            p1y ^= p2y & i; p2y ^= p1y & i; p1y ^= p2y & i;
            xStep = dx * (1L << XyShift) / (ay | 1);
            yStep = XyOne;
            ecount = (int)((p2y - p1y) >> XyShift);
        }

        p1x += XyOne >> 1;
        p1y += XyOne >> 1;
        void PutChecked(long x, long y)
        {
            int xi = (int)x, yi = (int)y;
            if (0 <= xi && xi < width && 0 <= yi && yi < height) Put(xi, yi, c);
        }

        PutChecked((p2x + (XyOne >> 1)) >> XyShift, (p2y + (XyOne >> 1)) >> XyShift);
        if (ax > ay)
        {
            p1x >>= XyShift;
            while (ecount >= 0)
            {
                PutChecked(p1x, p1y >> XyShift);
                p1x++;
                p1y += yStep;
                ecount--;
            }
        }
        else
        {
            p1y >>= XyShift;
            while (ecount >= 0)
            {
                PutChecked(p1x >> XyShift, p1y);
                p1x += xStep;
                p1y++;
                ecount--;
            }
        }
    }

    /// <summary><c>LineAA</c>: an antialiased thin line between fixed-point end points (3 channels).</summary>
    private void LineAAImpl(long p1x, long p1y, long p2x, long p2y, (byte B, byte G, byte R) color)
    {
        long sw = (long)width << XyShift, sh = (long)height << XyShift;
        if (!ClipLine(sw, sh, ref p1x, ref p1y, ref p2x, ref p2y)) return;
        long dx = p2x - p1x, dy = p2y - p1y;
        long j = dx < 0 ? -1 : 0, ax = (dx ^ j) - j;
        long i = dy < 0 ? -1 : 0, ay = (dy ^ i) - i;
        long xStep, yStep;
        int ecount, scount = 0, slope;
        if (ax > ay)
        {
            dy = (dy ^ j) - j;
            p1x ^= p2x & j; p2x ^= p1x & j; p1x ^= p2x & j;
            p1y ^= p2y & j; p2y ^= p1y & j; p1y ^= p2y & j;
            xStep = XyOne;
            yStep = (long)((ulong)dy << XyShift) / (ax | 1);
            p2x += XyOne;
            ecount = (int)((p2x >> XyShift) - (p1x >> XyShift));
            j = -(p1x & (XyOne - 1));
            p1y += ((yStep * j) >> XyShift) + (XyOne >> 1);
            slope = (int)((yStep >> (XyShift - 5)) & 0x3f);
            slope ^= yStep < 0 ? 0x3f : 0;
            i = (p1x >> (XyShift - 7)) & 0x78;
            j = (p2x >> (XyShift - 7)) & 0x78;
        }
        else
        {
            dx = (dx ^ i) - i;
            p1x ^= p2x & i; p2x ^= p1x & i; p1x ^= p2x & i;
            p1y ^= p2y & i; p2y ^= p1y & i; p1y ^= p2y & i;
            xStep = (long)((ulong)dx << XyShift) / (ay | 1);
            yStep = XyOne;
            p2y += XyOne;
            ecount = (int)((p2y >> XyShift) - (p1y >> XyShift));
            j = -(p1y & (XyOne - 1));
            p1x += ((xStep * j) >> XyShift) + (XyOne >> 1);
            slope = (int)((xStep >> (XyShift - 5)) & 0x3f);
            slope ^= xStep < 0 ? 0x3f : 0;
            i = (p1y >> (XyShift - 7)) & 0x78;
            j = (p2y >> (XyShift - 7)) & 0x78;
        }

        slope = (slope & 0x20) != 0 ? 0x100 : SlopeCorrTable[slope];
        Span<int> ep = stackalloc int[9];
        {
            int t0 = slope << 7;
            int t1 = ((0x78 - (int)i) | 4) * slope;
            int t2 = ((int)j | 4) * slope;
            ep[0] = 0;
            ep[8] = slope;
            ep[1] = ep[3] = (int)(((((j - i) & 0x78) | 4) * slope >> 8) & 0x1ff);
            ep[2] = (t1 >> 8) & 0x1ff;
            ep[4] = (int)(((((j - i) + 0x80) | 4) * slope >> 8) & 0x1ff);
            ep[5] = ((t1 + t0) >> 8) & 0x1ff;
            ep[6] = (t2 >> 8) & 0x1ff;
            ep[7] = ((t2 + t0) >> 8) & 0x1ff;
        }

        void PutAA(int x, int y, int a)
        {
            int o = y * step + x * 3;
            img[o] = Blend(img[o], color.B, a);
            img[o + 1] = Blend(img[o + 1], color.G, a);
            img[o + 2] = Blend(img[o + 2], color.R, a);
        }

        if (ax > ay)
        {
            int x = (int)(p1x >> XyShift);
            for (; ecount >= 0; x++, p1y += yStep, scount++, ecount--)
            {
                if ((uint)x >= (uint)width) continue;
                int y = (int)((p1y >> XyShift) - 1);
                int epCorr = ep[(((scount >= 2 ? 1 : 0) + 1) & (scount | 2)) * 3 + (((ecount >= 2 ? 1 : 0) + 1) & (ecount | 2))];
                int dist = (int)((p1y >> (XyShift - 5)) & 31);
                int a = (epCorr * FilterTable[dist + 32] >> 8) & 0xff;
                if ((uint)y < (uint)height) PutAA(x, y, a);
                a = (epCorr * FilterTable[dist] >> 8) & 0xff;
                if ((uint)(y + 1) < (uint)height) PutAA(x, y + 1, a);
                a = (epCorr * FilterTable[63 - dist] >> 8) & 0xff;
                if ((uint)(y + 2) < (uint)height) PutAA(x, y + 2, a);
            }
        }
        else
        {
            int y = (int)(p1y >> XyShift);
            for (; ecount >= 0; y++, p1x += xStep, scount++, ecount--)
            {
                if ((uint)y >= (uint)height) continue;
                int x = (int)((p1x >> XyShift) - 1);
                int epCorr = ep[(((scount >= 2 ? 1 : 0) + 1) & (scount | 2)) * 3 + (((ecount >= 2 ? 1 : 0) + 1) & (ecount | 2))];
                int dist = (int)((p1x >> (XyShift - 5)) & 31);
                int a = (epCorr * FilterTable[dist + 32] >> 8) & 0xff;
                if ((uint)x < (uint)width) PutAA(x, y, a);
                a = (epCorr * FilterTable[dist] >> 8) & 0xff;
                if ((uint)(x + 1) < (uint)width) PutAA(x + 1, y, a);
                a = (epCorr * FilterTable[63 - dist] >> 8) & 0xff;
                if ((uint)(x + 2) < (uint)width) PutAA(x + 2, y, a);
            }
        }
    }

    private static byte Blend(byte dst, byte c, int a)
    {
        int v = dst;
        v += ((c - v) * a + 127) >> 8;
        v += ((c - v) * a + 127) >> 8;
        return (byte)v;
    }

    /// <summary><c>FillConvexPoly(img, v, npts, color, line_type, shift)</c>.</summary>
    private void FillConvexPoly(ReadOnlySpan<(long X, long Y)> v, (byte, byte, byte) color, int lineType, int shift)
    {
        int npts = v.Length;
        int delta = 1 << shift >> 1;
        int imin = 0, edges = npts;
        int delta1, delta2;
        if (lineType < LineAA) delta1 = delta2 = XyOne >> 1;
        else (delta1, delta2) = (XyOne - 1, 0);
        var p0 = v[npts - 1];
        p0.X <<= XyShift - shift;
        p0.Y <<= XyShift - shift;
        long xmin = v[0].X, xmax = v[0].X, ymin = v[0].Y, ymax = v[0].Y;
        for (int k = 0; k < npts; k++)
        {
            var p = v[k];
            if (p.Y < ymin)
            {
                ymin = p.Y;
                imin = k;
            }

            ymax = Math.Max(ymax, p.Y);
            xmax = Math.Max(xmax, p.X);
            xmin = Math.Min(xmin, p.X);
            p.X <<= XyShift - shift;
            p.Y <<= XyShift - shift;
            if (lineType <= 8)
            {
                if (shift == 0) Line(p0.X >> XyShift, p0.Y >> XyShift, p.X >> XyShift, p.Y >> XyShift, color);
                else Line2(p0.X, p0.Y, p.X, p.Y, color);
            }
            else
            {
                LineAAImpl(p0.X, p0.Y, p.X, p.Y, color);
            }

            p0 = p;
        }

        xmin = (xmin + delta) >> shift;
        xmax = (xmax + delta) >> shift;
        ymin = (ymin + delta) >> shift;
        ymax = (ymax + delta) >> shift;
        if (npts < 3 || (int)xmax < 0 || (int)ymax < 0 || (int)xmin >= width || (int)ymin >= height) return;
        ymax = Math.Min(ymax, height - 1);
        Span<int> eIdx = [imin, imin], eDi = [1, npts - 1], eYe = [(int)ymin, (int)ymin];
        Span<long> eX = [-XyOne, -XyOne], eDx = [0, 0];
        int y = (int)ymin;
        do
        {
            if (lineType < LineAA || y < (int)ymax || y == (int)ymin)
            {
                for (int e = 0; e < 2; e++)
                {
                    if (y < eYe[e]) continue;
                    int idx0 = eIdx[e], di = eDi[e];
                    int idx = idx0 + di;
                    if (idx >= npts) idx -= npts;
                    for (; edges-- > 0;)
                    {
                        int ty = (int)((v[idx].Y + delta) >> shift);
                        if (ty > y)
                        {
                            long xs = v[idx0].X, xe = v[idx].X;
                            if (shift != XyShift)
                            {
                                xs <<= XyShift - shift;
                                xe <<= XyShift - shift;
                            }

                            eYe[e] = ty;
                            eDx[e] = ((xe - xs) * 2 + ((long)ty - y)) / (2 * ((long)ty - y));
                            eX[e] = xs;
                            eIdx[e] = idx;
                            break;
                        }

                        idx0 = idx;
                        idx += di;
                        if (idx >= npts) idx -= npts;
                    }
                }
            }

            if (edges < 0) break;
            if (y >= 0)
            {
                int left = 0, right = 1;
                if (eX[0] > eX[1]) (left, right) = (1, 0);
                int xx1 = (int)((eX[left] + delta1) >> XyShift);
                int xx2 = (int)((eX[right] + delta2) >> XyShift);
                if (xx2 >= 0 && xx1 < width)
                {
                    if (xx1 < 0) xx1 = 0;
                    if (xx2 >= width) xx2 = width - 1;
                    HLine(y, xx1, xx2, color);
                }
            }

            eX[0] += eDx[0];
            eX[1] += eDx[1];
        } while (++y <= (int)ymax);
    }

    /// <summary><c>Circle(img, center, radius, color, fill)</c>.</summary>
    private void Circle(long cx, long cy, long radius, (byte, byte, byte) color, bool fill)
    {
        long err = 0, dx = radius, dy = 0, plus = 1, minus = (radius << 1) - 1;
        bool inside = cx >= radius && cx < width - radius && cy >= radius && cy < height - radius;
        while (dx >= dy)
        {
            long y11 = cy - dy, y12 = cy + dy, y21 = cy - dx, y22 = cy + dx;
            long x11 = cx - dx, x12 = cx + dx, x21 = cx - dy, x22 = cx + dy;
            if (inside)
            {
                if (!fill)
                {
                    Put(x11, y11, color); Put(x11, y12, color); Put(x12, y11, color); Put(x12, y12, color);
                    Put(x21, y21, color); Put(x21, y22, color); Put(x22, y21, color); Put(x22, y22, color);
                }
                else
                {
                    HLine(y11, x11, x12, color);
                    HLine(y12, x11, x12, color);
                    HLine(y21, x21, x22, color);
                    HLine(y22, x21, x22, color);
                }
            }
            else if (x11 < width && x12 >= 0 && y21 < height && y22 >= 0)
            {
                if (fill)
                {
                    x11 = Math.Max(x11, 0);
                    x12 = Math.Min(x12, width - 1);
                }

                if (y11 >= 0 && y11 < height)
                {
                    if (!fill)
                    {
                        if (x11 >= 0) Put(x11, y11, color);
                        if (x12 < width) Put(x12, y11, color);
                    }
                    else HLine(y11, x11, x12, color);
                }

                if (y12 >= 0 && y12 < height)
                {
                    if (!fill)
                    {
                        if (x11 >= 0) Put(x11, y12, color);
                        if (x12 < width) Put(x12, y12, color);
                    }
                    else HLine(y12, x11, x12, color);
                }

                if (x21 < width && x22 >= 0)
                {
                    if (fill)
                    {
                        x21 = Math.Max(x21, 0);
                        x22 = Math.Min(x22, width - 1);
                    }

                    if (y21 >= 0 && y21 < height)
                    {
                        if (!fill)
                        {
                            if (x21 >= 0) Put(x21, y21, color);
                            if (x22 < width) Put(x22, y21, color);
                        }
                        else HLine(y21, x21, x22, color);
                    }

                    if (y22 >= 0 && y22 < height)
                    {
                        if (!fill)
                        {
                            if (x21 >= 0) Put(x21, y22, color);
                            if (x22 < width) Put(x22, y22, color);
                        }
                        else HLine(y22, x21, x22, color);
                    }
                }
            }

            dy++;
            err += plus;
            plus += 2;
            long mask = (err <= 0 ? 1 : 0) - 1;
            err -= minus & mask;
            dx += mask;
            minus -= mask & 2;
        }
    }

    /// <summary><c>ellipse2Poly(Point2d, Size2d, angle, arc_start, arc_end, delta, pts)</c>.</summary>
    private static List<(double X, double Y)> Ellipse2Poly(double cxd, double cyd, double aw, double ah, int angle, int arcStart, int arcEnd, int delta)
    {
        while (angle < 0) angle += 360;
        while (angle > 360) angle -= 360;
        if (arcStart > arcEnd) (arcStart, arcEnd) = (arcEnd, arcStart);
        while (arcStart < 0)
        {
            arcStart += 360;
            arcEnd += 360;
        }

        while (arcEnd > 360)
        {
            arcEnd -= 360;
            arcStart -= 360;
        }

        if (arcEnd - arcStart > 360) (arcStart, arcEnd) = (0, 360);
        int sa = angle + (angle < 0 ? 360 : 0);
        float beta = SinTable[sa], alpha = SinTable[450 - sa];
        var pts = new List<(double, double)>();
        for (int k = arcStart; k < arcEnd + delta; k += delta)
        {
            int an = k;
            if (an > arcEnd) an = arcEnd;
            if (an < 0) an += 360;
            double x = aw * SinTable[450 - an];
            double y = ah * SinTable[an];
            pts.Add((cxd + x * alpha - y * beta, cyd + x * beta + y * alpha));
        }

        if (pts.Count == 1) pts = [(cxd, cyd), (cxd, cyd)];
        return pts;
    }

    /// <summary><c>EllipseEx</c> for a filled full ellipse (thickness &lt; 0, arc 0..360).</summary>
    private void EllipseExFilled(long cx, long cy, long aw, long ah, (byte, byte, byte) color, int lineType)
    {
        aw = Math.Abs(aw);
        ah = Math.Abs(ah);
        int delta = (int)((Math.Max(aw, ah) + (XyOne >> 1)) >> XyShift);
        delta = delta < 3 ? 90 : delta < 10 ? 30 : delta < 15 ? 18 : 5;
        var raw = Ellipse2Poly(cx, cy, aw, ah, 0, 0, 360, delta);
        var v = new List<(long X, long Y)>();
        (long, long) prev = (unchecked((long)0xFFFFFFFFFFFFFFFF), unchecked((long)0xFFFFFFFFFFFFFFFF));
        foreach (var (x, y) in raw)
        {
            long px = CvRound(x / XyOne) << XyShift, py = CvRound(y / XyOne) << XyShift;
            px += CvRound(x - px);
            py += CvRound(y - py);
            if ((px, py) != prev)
            {
                v.Add((px, py));
                prev = (px, py);
            }
        }

        if (v.Count <= 1) v = [(cx, cy), (cx, cy)];
        FillConvexPoly(v.ToArray(), color, lineType, XyShift);
    }

    /// <summary><c>ThickLine(img, p0, p1, color, thickness, line_type, flags, shift)</c>.</summary>
    private void ThickLine(long p0x, long p0y, long p1x, long p1y, (byte, byte, byte) color, int thickness, int lineType, int flags, int shift)
    {
        bool Contains(long x, long y) => x >= 0 && x < width && y >= 0 && y < height;
        if (thickness > 1 && shift == 0 && (!Contains(p0x, p0y) || !Contains(p1x, p1y)))
        {
            long margin = thickness;
            p0x += margin; p0y += margin; p1x += margin; p1y += margin;
            ClipLine(width + 2 * margin, height + 2 * margin, ref p0x, ref p0y, ref p1x, ref p1y);
            p0x -= margin; p0y -= margin; p1x -= margin; p1y -= margin;
        }

        p0x <<= XyShift - shift;
        p0y <<= XyShift - shift;
        p1x <<= XyShift - shift;
        p1y <<= XyShift - shift;
        if (thickness <= 1)
        {
            if (lineType < LineAA)
            {
                if (lineType == 1 || lineType == 8 || shift == 0)
                {
                    Line((p0x + (XyOne >> 1)) >> XyShift, (p0y + (XyOne >> 1)) >> XyShift,
                         (p1x + (XyOne >> 1)) >> XyShift, (p1y + (XyOne >> 1)) >> XyShift, color);
                }
                else
                {
                    Line2(p0x, p0y, p1x, p1y, color);
                }
            }
            else
            {
                LineAAImpl(p0x, p0y, p1x, p1y, color);
            }

            return;
        }

        const double InvXyOne = 1.0 / XyOne;
        double dx = (p0x - p1x) * InvXyOne, dy = (p1y - p0y) * InvXyOne;
        double r = dx * dx + dy * dy;
        int oddThickness = thickness & 1;
        thickness <<= XyShift - 1;
        if (Math.Abs(r) > 2.220446049250313e-16)
        {
            r = (thickness + oddThickness * XyOne * 0.5) / Math.Sqrt(r);
            long dpx = CvRound(dy * r), dpy = CvRound(dx * r);
            (long, long)[] pt = [(p0x + dpx, p0y + dpy), (p0x - dpx, p0y - dpy), (p1x - dpx, p1y - dpy), (p1x + dpx, p1y + dpy)];
            FillConvexPoly(pt, color, lineType, XyShift);
        }

        for (int k = 0; k < 2; k++)
        {
            if ((flags & (k + 1)) != 0)
            {
                if (lineType < LineAA)
                {
                    long cx = (p0x + (XyOne >> 1)) >> XyShift, cy = (p0y + (XyOne >> 1)) >> XyShift;
                    Circle(cx, cy, (thickness + (XyOne >> 1)) >> XyShift, color, true);
                }
                else
                {
                    EllipseExFilled(p0x, p0y, thickness, thickness, color, lineType);
                }
            }

            p0x = p1x;
            p0y = p1y;
        }
    }

    /// <summary><c>PolyLine(img, v, count, is_closed, color, thickness, line_type, shift)</c>.</summary>
    private void PolyLine(ReadOnlySpan<(long X, long Y)> v, bool closed, (byte, byte, byte) color, int thickness, int lineType, int shift)
    {
        if (v.Length <= 0) return;
        int k = closed ? v.Length - 1 : 0;
        int flags = 2 + (closed ? 0 : 1);
        var p0 = v[k];
        for (k = closed ? 0 : 1; k < v.Length; k++)
        {
            var p = v[k];
            ThickLine(p0.X, p0.Y, p.X, p.Y, color, thickness, lineType, flags, shift);
            p0 = p;
            flags = 2;
        }
    }

    /// <summary><c>cv::rectangle(img, pt1, pt2, color, thickness, lineType)</c> (shift 0).</summary>
    public void Rectangle(int x0, int y0, int x1, int y1, (byte B, byte G, byte R) color, int thickness, int lineType = Line8)
    {
        (long, long)[] pt = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
        if (thickness >= 0) PolyLine(pt, true, color, thickness, lineType, 0);
        else FillConvexPoly(pt, color, lineType, 0);
    }

    /// <summary><c>cv::putText(img, text, org, FONT_HERSHEY_SIMPLEX, fontScale, color, thickness, lineType)</c>.</summary>
    public void PutText(string text, int orgX, int orgY, double fontScale, (byte B, byte G, byte R) color, int thickness, int lineType)
    {
        if (text.Length == 0) return;
        const int baseLine = -9;   // -(HersheySimplex[0] & 15)
        int hscale = (int)CvRound(fontScale * XyOne), vscale = hscale;
        long viewX = (long)orgX << XyShift;
        long viewY = ((long)orgY << XyShift) + baseLine * vscale;
        var pts = new List<(long X, long Y)>();
        foreach (byte b in System.Text.Encoding.UTF8.GetBytes(text))
        {
            int c = b;
            if (c >= 127 || c < ' ') c = '?';   // readCheck for the simplex font
            string g = SimplexGlyphs[c - ' '];
            long px = g[0] - 'R', py = g[1] - 'R';
            long dx = py * hscale;
            viewX -= px * hscale;
            pts.Clear();
            for (int p = 2; ; )
            {
                if (p >= g.Length || g[p] == ' ')
                {
                    if (pts.Count > 1) PolyLine(pts.ToArray(), false, color, thickness, lineType, XyShift);
                    if (p++ >= g.Length) break;
                    pts.Clear();
                }
                else
                {
                    px = g[p] - 'R';
                    py = g[p + 1] - 'R';
                    p += 2;
                    pts.Add((px * hscale + viewX, py * vscale + viewY));
                }
            }

            viewX += dx;
        }
    }
}
