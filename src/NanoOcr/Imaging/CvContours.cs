namespace NanoOcr.Imaging;

/// <summary>An integer image point.</summary>
public readonly record struct PointI(int X, int Y);

/// <summary>
/// OpenCV's <c>findContours(img, RETR_LIST, CHAIN_APPROX_SIMPLE)</c> as OpenCV 5.1 runs it for a
/// one-channel byte image when no hierarchy is asked for (<c>findTRUContours</c>,
/// <c>modules/imgproc/src/contours_truco.cpp</c>), and the 2 × 2 <c>dilate</c> of the DB
/// post-processing.
/// </summary>
/// <remarks>
/// The tracer pads the image by one zero pixel, binarizes it to 0 / 255 and scans it in raster
/// order: an unvisited 255 at the start of a run begins an outer border (traced counter-clockwise
/// from direction 5), and the last pixel of a run that is not a marked right edge, whose up-right
/// neighbour is set, begins a hole border (from direction 1). Pixels a border leaves to the right
/// are marked 100, others it passes 200. The contours come out in reverse scan order, and
/// <c>CHAIN_APPROX_SIMPLE</c> then drops every point whose incoming and outgoing steps are equal.
/// With several threads OpenCV splits the rows into stripes and zips the contours at the seams back
/// into this order; the single-stripe scan here is that order.
/// </remarks>
public static class CvContours
{
    private const byte Foreground = 255;
    private const byte VisitedRight = 100;
    private const byte Visited = 200;

    private static readonly int[] Dx = [1, 1, 0, -1, -1, -1, 0, 1];
    private static readonly int[] Dy = [0, -1, -1, -1, 0, 1, 1, 1];

    /// <summary>
    /// <c>cv2.findContours(src, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]</c> for a
    /// <paramref name="width"/> × <paramref name="height"/> byte image (nonzero = set).
    /// </summary>
    public static List<PointI[]> FindList(ReadOnlySpan<byte> src, int width, int height)
    {
        int cols = width + 2, rows = height + 2;
        byte[] p = System.Buffers.ArrayPool<byte>.Shared.Rent(cols * rows);
        try
        {
            Array.Clear(p, 0, cols); // the pooled buffer starts with garbage
            Array.Clear(p, (rows - 1) * cols, cols);
            for (int y = 0; y < height; y++)
            {
                int row = (y + 1) * cols;
                p[row] = 0;
                p[row + cols - 1] = 0;
                ReadOnlySpan<byte> s = src.Slice(y * width, width);
                for (int x = 0; x < width; x++)
                {
                    p[row + 1 + x] = s[x] != 0 ? Foreground : (byte)0;
                }
            }

            Span<int> offsets = stackalloc int[16];
            offsets[0] = 1;
            offsets[1] = -cols + 1;
            offsets[2] = -cols;
            offsets[3] = -cols - 1;
            offsets[4] = -1;
            offsets[5] = cols - 1;
            offsets[6] = cols;
            offsets[7] = cols + 1;
            offsets[..8].CopyTo(offsets[8..]);

            var contours = new List<PointI[]>();
            var buffer = new List<PointI>(256);
            int start = 1, end = rows - 1;
            for (int r = start; r <= end; r++)
            {
                int row = r * cols;
                for (int c = 1; c < cols - 1;)
                {
                    c = FindStart(p, row, cols, c);
                    if (c == cols)
                    {
                        break;
                    }

                    if (p[row + c] == Foreground && r < end)
                    {
                        if (Trace(p, offsets, buffer, r, c, cols, start, external: true))
                        {
                            Emit(buffer, contours);
                        }
                    }

                    c = FindEnd(p, row, cols, c + 1);
                    if (c >= cols)
                    {
                        break;
                    }

                    if (p[row + c - 1] > VisitedRight && r > start)
                    {
                        if (Trace(p, offsets, buffer, r, c - 1, cols, start, external: false))
                        {
                            Emit(buffer, contours);
                        }
                    }
                }
            }

            contours.Reverse();
            for (int i = 0; i < contours.Count; i++)
            {
                contours[i] = ApproxSimple(contours[i]);
            }

            return contours;
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(p);
        }
    }

    private static void Emit(List<PointI> buffer, List<PointI[]> contours)
    {
        if (buffer.Count > 1 && buffer[^1] == buffer[0])
        {
            buffer.RemoveAt(buffer.Count - 1);
        }

        contours.Add(buffer.ToArray());
    }

    private static int FindStart(byte[] p, int row, int cols, int j)
    {
        int k = p.AsSpan(row + j, cols - j).IndexOfAnyExcept((byte)0);
        return k < 0 ? cols : j + k;
    }

    private static int FindEnd(byte[] p, int row, int cols, int j)
    {
        if (j >= cols)
        {
            return j;
        }

        int k = p.AsSpan(row + j, cols - j).IndexOf((byte)0);
        return k < 0 ? cols : j + k;
    }

    /// <summary><c>TRUCOntourTracer::traceContour</c>.</summary>
    private static bool Trace(byte[] p, ReadOnlySpan<int> offsets, List<PointI> buffer, int r, int c, int cols, int rowStart, bool external)
    {
        buffer.Clear();
        int cx = c, cy = r;
        int startDir = -1, searchIdx = external ? 5 : 1, dir = -1;
        int cur = (r * cols) + c, startPtr = cur;
        bool firstMove = true;
        if (!external)
        {
            int n = 0;
            for (; n < 8; n++)
            {
                int idx = searchIdx + n;
                if (p[cur + offsets[idx]] == 0)
                {
                    continue;
                }

                if (cx + Dx[idx & 7] != c + 1 || cy + Dy[idx & 7] != r - 1)
                {
                    return false;
                }

                break;
            }

            if (n == 8)
            {
                return false; // isolated pixels are not holes
            }
        }

        while (true)
        {
            buffer.Add(new PointI(cx - 1, cy - 1));
            for (int n = 0; n < 8; n++)
            {
                int idx = searchIdx + n;
                int neighbor = cur + offsets[idx];
                if (p[neighbor] == 0)
                {
                    continue;
                }

                dir = idx & 7;
                cy += Dy[dir];
                cx += Dx[dir];
                if (cy < rowStart)
                {
                    return false;
                }

                if (searchIdx <= 1 || dir <= searchIdx - 2)
                {
                    p[cur] = VisitedRight;
                }
                else if (p[cur] == Foreground)
                {
                    p[cur] = Visited;
                }

                if (cur == startPtr && !firstMove && dir == startDir)
                {
                    return true;
                }

                cur = neighbor;
                searchIdx = (dir + 6) & 7;
                break;
            }

            if (firstMove)
            {
                if (dir == -1)
                {
                    p[cur] = VisitedRight; // a single pixel
                    break;
                }

                startDir = dir;
                firstMove = false;
            }
        }

        return true;
    }

    /// <summary><c>approxContour(…, CHAIN_APPROX_SIMPLE)</c>: drops points where the step does not change.</summary>
    private static PointI[] ApproxSimple(PointI[] pts)
    {
        int n = pts.Length;
        if (n <= 1)
        {
            return pts;
        }

        var result = new List<PointI>(n);
        for (int i = 0; i < n; i++)
        {
            PointI prev = pts[i == 0 ? n - 1 : i - 1], cur = pts[i], next = pts[i == n - 1 ? 0 : i + 1];
            if (cur.X - prev.X != next.X - cur.X || cur.Y - prev.Y != next.Y - cur.Y)
            {
                result.Add(cur);
            }
        }

        if (result.Count == 0)
        {
            result.Add(pts[0]);
        }

        return result.ToArray();
    }

    /// <summary>
    /// <c>cv2.dilate(src, np.ones((2, 2), np.uint8))</c>: the kernel's anchor is its (1, 1) element,
    /// so each output is the maximum of the input at (x−1…x, y−1…y); outside the image is ignored.
    /// </summary>
    public static void Dilate2x2(ReadOnlySpan<byte> src, Span<byte> dst, int width, int height)
    {
        for (int y = 0; y < height; y++)
        {
            ReadOnlySpan<byte> r1 = src.Slice(y * width, width);
            ReadOnlySpan<byte> r0 = y > 0 ? src.Slice((y - 1) * width, width) : r1;
            Span<byte> d = dst.Slice(y * width, width);
            d[0] = Math.Max(r0[0], r1[0]);
            for (int x = 1; x < width; x++)
            {
                d[x] = Math.Max(Math.Max(r0[x], r1[x]), Math.Max(r0[x - 1], r1[x - 1]));
            }
        }
    }
}
