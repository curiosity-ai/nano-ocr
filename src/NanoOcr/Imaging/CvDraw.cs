namespace NanoOcr.Imaging;

/// <summary>
/// OpenCV's <c>fillPoly</c> for one polygon on a one-channel byte image (8-connected edges, no
/// shift) and <c>cv2.mean(src, mask)</c> on floats — the box score of the DB post-processing
/// (<c>modules/imgproc/src/drawing.cpp</c>: <c>CollectPolyEdges</c>, <c>FillEdgeCollection</c>,
/// <c>Line</c>, <c>LineIterator</c>, <c>clipLine</c>).
/// </summary>
public static class CvDraw
{
    private const int XyShift = 16;
    private const long XyOne = 1L << XyShift;

    private struct PolyEdge
    {
        public int Y0, Y1;
        public long X, Dx;
        public int Next; // index into the edge list, -1 for none
    }

    /// <summary><c>cv2.fillPoly(img, [pts], color)</c> with <c>lineType=LINE_8</c>, <c>shift=0</c>.</summary>
    public static void FillPoly(Span<byte> img, int width, int height, ReadOnlySpan<PointI> pts, byte color)
    {
        int count = pts.Length;
        if (count == 0)
        {
            return;
        }

        var edges = new List<PolyEdge>(count + 1);
        long pt0x = (long)pts[count - 1].X << XyShift, pt0y = pts[count - 1].Y;
        for (int i = 0; i < count; i++)
        {
            long pt1x = (long)pts[i].X << XyShift, pt1y = pts[i].Y;
            long t0x = (pt0x + (XyOne >> 1)) >> XyShift, t0y = pt0y;
            long t1x = (pt1x + (XyOne >> 1)) >> XyShift, t1y = pt1y;
            Line(img, width, height, (int)t0x, (int)t0y, (int)t1x, (int)t1y, color);

            long pt0cy = pt0y, pt1cy = pt1y;
            if ((ulong)t0x >= (ulong)width || (ulong)t1x >= (ulong)width || (ulong)t0y >= (ulong)height || (ulong)t1y >= (ulong)height)
            {
                ClipLine(width, height, ref t0x, ref t0y, ref t1x, ref t1y);
                if (t0y != t1y)
                {
                    pt0cy = t0y;
                    pt1cy = t1y;
                }
            }

            long pt0cx = t0x << XyShift, pt1cx = t1x << XyShift;
            if (pt0y != pt1y)
            {
                var e = new PolyEdge { Dx = (pt1cx - pt0cx) / (pt1cy - pt0cy), Next = -1 };
                if (pt0y < pt1y)
                {
                    e.Y0 = (int)pt0y;
                    e.Y1 = (int)pt1y;
                    e.X = pt0cx + ((pt0y - pt0cy) * e.Dx);
                }
                else
                {
                    e.Y0 = (int)pt1y;
                    e.Y1 = (int)pt0y;
                    e.X = pt1cx + ((pt1y - pt1cy) * e.Dx);
                }

                edges.Add(e);
            }

            pt0x = pt1x;
            pt0y = pt1y;
        }

        FillEdgeCollection(img, width, height, edges, color);
    }

    private static void FillEdgeCollection(Span<byte> img, int width, int height, List<PolyEdge> edgeList, byte color)
    {
        int total = edgeList.Count;
        if (total < 2)
        {
            return;
        }

        int yMax = int.MinValue, yMin = int.MaxValue;
        long xMax = unchecked((long)0xFFFFFFFFFFFFFFFF), xMin = 0x7FFFFFFFFFFFFFFF;
        foreach (PolyEdge e1 in edgeList)
        {
            long x1 = e1.X + ((e1.Y1 - e1.Y0) * e1.Dx);
            yMin = Math.Min(yMin, e1.Y0);
            yMax = Math.Max(yMax, e1.Y1);
            xMin = Math.Min(xMin, e1.X);
            xMax = Math.Max(xMax, e1.X);
            xMin = Math.Min(xMin, x1);
            xMax = Math.Max(xMax, x1);
        }

        if (yMax < 0 || yMin >= height || xMax < 0 || xMin >= ((long)width << XyShift))
        {
            return;
        }

        // std::sort by (y0, x, dx); edges equal in all three are interchangeable.
        PolyEdge[] edges = edgeList.ToArray();
        Array.Sort(edges, static (a, b) => a.Y0 != b.Y0 ? a.Y0.CompareTo(b.Y0) : a.X != b.X ? a.X.CompareTo(b.X) : a.Dx.CompareTo(b.Dx));
        Array.Resize(ref edges, total + 2);
        edges[total] = new PolyEdge { Y0 = int.MaxValue, Next = -1 }; // sentinel
        int head = total + 1; // the list head ("tmp" in the C++)
        edges[head] = new PolyEdge { Next = -1 };
        int i = 0;
        int e = 0;
        yMax = Math.Min(yMax, height);
        long delta = XyOne - 1;

        for (int y = edges[e].Y0; y < yMax; y++)
        {
            int draw = 0;
            bool clipline = y < 0;
            int prelast = head;
            int last = edges[head].Next;
            while (last >= 0 || edges[e].Y0 == y)
            {
                if (last >= 0 && edges[last].Y1 == y)
                {
                    // exclude edge if y reaches its lower point
                    edges[prelast].Next = edges[last].Next;
                    last = edges[last].Next;
                    continue;
                }

                int keepPrelast = prelast;
                if (last >= 0 && (edges[e].Y0 > y || edges[last].X < edges[e].X))
                {
                    // go to the next edge in active list
                    prelast = last;
                    last = edges[last].Next;
                }
                else if (i < total)
                {
                    // insert new edge into active list if y reaches its upper point
                    edges[prelast].Next = e;
                    edges[e].Next = last;
                    prelast = e;
                    e = ++i;
                }
                else
                {
                    break;
                }

                if (draw != 0)
                {
                    if (!clipline)
                    {
                        int x1, x2;
                        if (edges[keepPrelast].X > edges[prelast].X)
                        {
                            x1 = (int)((edges[prelast].X + delta) >> XyShift);
                            x2 = (int)(edges[keepPrelast].X >> XyShift);
                        }
                        else
                        {
                            x1 = (int)((edges[keepPrelast].X + delta) >> XyShift);
                            x2 = (int)(edges[prelast].X >> XyShift);
                        }

                        if (x1 < width && x2 >= 0)
                        {
                            x1 = Math.Max(x1, 0);
                            x2 = Math.Min(x2, width - 1);
                            if (x2 >= x1)
                            {
                                img.Slice((y * width) + x1, x2 - x1 + 1).Fill(color);
                            }
                        }
                    }

                    edges[keepPrelast].X += edges[keepPrelast].Dx;
                    edges[prelast].X += edges[prelast].Dx;
                }

                draw ^= 1;
            }

            // sort edges (bubble sort)
            int keep = -1;
            do
            {
                prelast = head;
                last = edges[head].Next;
                int lastExchange = -1;
                while (last != keep && edges[last].Next >= 0)
                {
                    int te = edges[last].Next;
                    if (edges[last].X > edges[te].X)
                    {
                        edges[prelast].Next = te;
                        edges[last].Next = edges[te].Next;
                        edges[te].Next = last;
                        prelast = te;
                        lastExchange = prelast;
                    }
                    else
                    {
                        prelast = last;
                        last = te;
                    }
                }

                if (lastExchange < 0)
                {
                    break;
                }

                keep = lastExchange;
            }
            while (keep != edges[head].Next && keep != head);
        }
    }

    /// <summary><c>clipLine(Size2l, Point2l&amp;, Point2l&amp;)</c>.</summary>
    private static bool ClipLine(long width, long height, ref long x1, ref long y1, ref long x2, ref long y2)
    {
        long right = width - 1, bottom = height - 1;
        if (width <= 0 || height <= 0)
        {
            return false;
        }

        int c1 = (x1 < 0 ? 1 : 0) + ((x1 > right ? 1 : 0) * 2) + ((y1 < 0 ? 1 : 0) * 4) + ((y1 > bottom ? 1 : 0) * 8);
        int c2 = (x2 < 0 ? 1 : 0) + ((x2 > right ? 1 : 0) * 2) + ((y2 < 0 ? 1 : 0) * 4) + ((y2 > bottom ? 1 : 0) * 8);
        if ((c1 & c2) == 0 && (c1 | c2) != 0)
        {
            long a;
            if ((c1 & 12) != 0)
            {
                a = c1 < 8 ? 0 : bottom;
                x1 += (long)((double)(a - y1) * (x2 - x1) / (y2 - y1));
                y1 = a;
                c1 = (x1 < 0 ? 1 : 0) + ((x1 > right ? 1 : 0) * 2);
            }

            if ((c2 & 12) != 0)
            {
                a = c2 < 8 ? 0 : bottom;
                x2 += (long)((double)(a - y2) * (x2 - x1) / (y2 - y1));
                y2 = a;
                c2 = (x2 < 0 ? 1 : 0) + ((x2 > right ? 1 : 0) * 2);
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

    /// <summary><c>Line(img, pt1, pt2, color, 8)</c>: an 8-connected line drawn left to right, clipped to the image.</summary>
    private static void Line(Span<byte> img, int width, int height, int x1, int y1, int x2, int y2, byte color)
    {
        if ((uint)x1 >= (uint)width || (uint)x2 >= (uint)width || (uint)y1 >= (uint)height || (uint)y2 >= (uint)height)
        {
            long a = x1, b = y1, c = x2, d = y2;
            if (!ClipLine(width, height, ref a, ref b, ref c, ref d))
            {
                return;
            }

            (x1, y1, x2, y2) = ((int)a, (int)b, (int)c, (int)d);
        }

        int deltaX = 1, deltaY = 1;
        int dx = x2 - x1, dy = y2 - y1;
        if (dx < 0)
        {
            // leftToRight: start from the other end
            dx = -dx;
            dy = -dy;
            x1 = x2;
            y1 = y2;
        }

        if (dy < 0)
        {
            dy = -dy;
            deltaY = -1;
        }

        bool vert = dy > dx;
        if (vert)
        {
            (dx, dy) = (dy, dx);
            (deltaX, deltaY) = (deltaY, deltaX);
        }

        int err = dx - (dy + dy);
        int plusDelta = dx + dx, minusDelta = -(dy + dy);
        int minusShift = deltaX, plusShift = 0, minusStep = 0, plusStep = deltaY;
        int n = dx + 1;
        if (vert)
        {
            (plusStep, plusShift) = (plusShift, plusStep);
            (minusStep, minusShift) = (minusShift, minusStep);
        }

        int px = x1, py = y1;
        for (int i = 0; i < n; i++)
        {
            img[(py * width) + px] = color;
            int mask = err < 0 ? -1 : 0;
            err += minusDelta + (plusDelta & mask);
            px += minusShift + (plusShift & mask);
            py += minusStep + (plusStep & mask);
        }
    }

    /// <summary>
    /// <c>cv2.mean(src, mask)[0]</c> for a one-channel float region: the masked values summed in
    /// double, times 1 / count (0 when the mask is empty).
    /// </summary>
    public static double MeanMasked(ReadOnlySpan<float> src, int srcStride, int x0, int y0, int width, int height, ReadOnlySpan<byte> mask)
    {
        double s = 0;
        int count = 0;
        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<float> row = src.Slice(((y0 + y) * srcStride) + x0, width);
            ReadOnlySpan<byte> m = mask.Slice(y * width, width);
            for (int x = 0; x < width; x++)
            {
                if (m[x] != 0)
                {
                    s += row[x];
                    count++;
                }
            }
        }

        return s * (count > 0 ? 1.0 / count : 0);
    }
}
