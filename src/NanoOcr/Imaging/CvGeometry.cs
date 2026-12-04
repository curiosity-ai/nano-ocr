namespace NanoOcr.Imaging;

/// <summary>A float image point.</summary>
public readonly record struct PointF(float X, float Y);

/// <summary>OpenCV's <c>RotatedRect</c>: centre, size and angle in degrees.</summary>
public readonly record struct RotatedRect(float CenterX, float CenterY, float Width, float Height, float Angle);

/// <summary>
/// OpenCV's <c>convexHull</c> (Sklansky), <c>minAreaRect</c> (rotating calipers),
/// <c>boxPoints</c>, <c>getPerspectiveTransform</c> and the 3 × 3 <c>invert</c>, with OpenCV's
/// float and double arithmetic step for step (<c>modules/geometry/src/convhull.cpp</c>,
/// <c>rotcalipers.cpp</c>, <c>geometry.cpp</c>, <c>modules/core/src/types.cpp</c>,
/// <c>lapack.cpp</c>, <c>matrix_decomp.cpp</c>). These are baseline (SSE3) code in OpenCV, so no
/// multiply-add is fused.
/// </summary>
public static class CvGeometry
{
    private static int Sign(long v) => (v > 0 ? 1 : 0) - (v < 0 ? 1 : 0);

    /// <summary><c>Sklansky_&lt;int, int64&gt;</c> over the sorted point order.</summary>
    private static int Sklansky(PointI[] pts, int[] order, int start, int end, Span<int> stack, int nsign, int sign2)
    {
        int incr = end > start ? 1 : -1;
        int pprev = start, pcur = pprev + incr, pnext = pcur + incr;
        int stacksize = 3;
        if (start == end || (pts[order[start]].X == pts[order[end]].X && pts[order[start]].Y == pts[order[end]].Y))
        {
            stack[0] = start;
            return 1;
        }

        stack[0] = pprev;
        stack[1] = pcur;
        stack[2] = pnext;
        end += incr;
        while (pnext != end)
        {
            int cury = pts[order[pcur]].Y;
            int nexty = pts[order[pnext]].Y;
            int by = nexty - cury;
            if (Sign(by) != nsign)
            {
                int ax = pts[order[pcur]].X - pts[order[pprev]].X, ay = cury - pts[order[pprev]].Y;
                int bx = pts[order[pnext]].X - pts[order[pcur]].X;
                long convexity = ((long)ay * bx) - ((long)ax * by);
                if (Sign(convexity) == sign2 && (ax != 0 || ay != 0))
                {
                    pprev = pcur;
                    pcur = pnext;
                    pnext += incr;
                    stack[stacksize] = pnext;
                    stacksize++;
                }
                else if (pprev == start)
                {
                    pcur = pnext;
                    stack[1] = pcur;
                    pnext += incr;
                    stack[2] = pnext;
                }
                else
                {
                    stack[stacksize - 2] = pnext;
                    pcur = pprev;
                    pprev = stack[stacksize - 4];
                    stacksize--;
                }
            }
            else
            {
                pnext += incr;
                stack[stacksize - 1] = pnext;
            }
        }

        return --stacksize;
    }

    /// <summary>
    /// <c>cv2.convexHull(points, clockwise=False, returnPoints=True)</c> on integer points
    /// (<c>convexHull_&lt;int, int64&gt;</c>), including its cyclic shift towards monotone indices.
    /// </summary>
    public static PointI[] ConvexHull(PointI[] data)
    {
        int total = data.Length;
        if (total == 0)
        {
            return [];
        }

        // std::sort by (x, y, address): a total order, so any correct sort gives the same result.
        int[] order = new int[total];
        for (int i = 0; i < total; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (a, b) =>
        {
            PointI p = data[a], q = data[b];
            return p.X != q.X ? p.X.CompareTo(q.X) : p.Y != q.Y ? p.Y.CompareTo(q.Y) : a.CompareTo(b);
        });

        int minyInd = 0, maxyInd = 0;
        for (int i = 1; i < total; i++)
        {
            int y = data[order[i]].Y;
            if (data[order[minyInd]].Y > y)
            {
                minyInd = i;
            }

            if (data[order[maxyInd]].Y < y)
            {
                maxyInd = i;
            }
        }

        var hull = new int[total];
        int nout = 0;
        int[] stackBuf = new int[total + 2];
        if (data[order[0]] == data[order[total - 1]])
        {
            hull[nout++] = 0;
        }
        else
        {
            bool clockwise = false; // minAreaRect's choice

            // upper half
            int tlCount = Sklansky(data, order, 0, maxyInd, stackBuf, -1, 1);
            int tlOff = 0, trOff = tlCount;
            int trCount = Sklansky(data, order, total - 1, maxyInd, stackBuf.AsSpan(trOff), -1, -1);
            if (!clockwise)
            {
                (tlOff, trOff) = (trOff, tlOff);
                (tlCount, trCount) = (trCount, tlCount);
            }

            for (int i = 0; i < tlCount - 1; i++)
            {
                hull[nout++] = stackBuf[tlOff + i];
            }

            for (int i = trCount - 1; i > 0; i--)
            {
                hull[nout++] = stackBuf[trOff + i];
            }

            int stopIdx = trCount > 2 ? stackBuf[trOff + 1] : tlCount > 2 ? stackBuf[tlOff + tlCount - 2] : -1;

            // lower half
            int blCount = Sklansky(data, order, 0, minyInd, stackBuf, 1, -1);
            int blOff = 0, brOff = blCount;
            int brCount = Sklansky(data, order, total - 1, minyInd, stackBuf.AsSpan(brOff), 1, 1);
            if (clockwise)
            {
                (blOff, brOff) = (brOff, blOff);
                (blCount, brCount) = (brCount, blCount);
            }

            if (stopIdx >= 0)
            {
                int checkIdx = blCount > 2 ? stackBuf[blOff + 1] : blCount + brCount > 2 ? stackBuf[brOff + 2 - blCount] : -1;
                if (checkIdx == stopIdx || (checkIdx >= 0 && data[order[checkIdx]] == data[order[stopIdx]]))
                {
                    // all the points lie on one line: the lower part mirrors the upper one
                    blCount = Math.Min(blCount, 2);
                    brCount = Math.Min(brCount, 2);
                }
            }

            for (int i = 0; i < blCount - 1; i++)
            {
                hull[nout++] = stackBuf[blOff + i];
            }

            for (int i = brCount - 1; i > 0; i--)
            {
                hull[nout++] = stackBuf[brOff + i];
            }

            for (int i = 0; i < nout; i++)
            {
                hull[i] = order[hull[i]];
            }

            // try to make the hull indices an ascending or descending sequence by a cyclic shift
            if (nout >= 3)
            {
                int minIdx = 0, maxIdx = 0, lt = 0;
                for (int i = 1; i < nout; i++)
                {
                    int idx = hull[i];
                    lt += hull[i - 1] < idx ? 1 : 0;
                    if (lt > 1 && lt <= i - 2)
                    {
                        break;
                    }

                    if (idx < hull[minIdx])
                    {
                        minIdx = i;
                    }

                    if (idx > hull[maxIdx])
                    {
                        maxIdx = i;
                    }
                }

                int mmdist = Math.Abs(maxIdx - minIdx);
                if ((mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt >= nout - 2))
                {
                    bool ascending = (maxIdx + 1) % nout == minIdx;
                    int i0 = ascending ? minIdx : maxIdx, j = i0;
                    if (i0 > 0)
                    {
                        int i = 0;
                        for (; i < nout; i++)
                        {
                            int currIdx = stackBuf[i] = hull[j];
                            int nextJ = j + 1 < nout ? j + 1 : 0;
                            int nextIdx = hull[nextJ];
                            if (i < nout - 1 && ascending != (currIdx < nextIdx))
                            {
                                break;
                            }

                            j = nextJ;
                        }

                        if (i == nout)
                        {
                            Array.Copy(stackBuf, hull, nout);
                        }
                    }
                }
            }

            var result = new PointI[nout];
            for (int i = 0; i < nout; i++)
            {
                result[i] = data[hull[i]];
            }

            return result;
        }

        return [data[order[hull[0]]]];
    }

    private static bool FirstVecIsRight(PointF v1, PointF v2)
    {
        // rotate90CW(v1) = (v1.y, -v1.x)
        float tx = v1.Y, ty = -v1.X;
        return (tx * v2.X) + (ty * v2.Y) < 0;
    }

    /// <summary><c>rotatingCalipers(points, n, orientation=1, CALIPERS_MINAREARECT)</c>: corner, vector 1, vector 2.</summary>
    private static (PointF Corner, PointF V1, PointF V2) RotatingCalipers(PointF[] points)
    {
        int n = points.Length;
        float minarea = float.MaxValue;
        var invVectLength = new float[n];
        var vect = new PointF[n];
        int left = 0, bottom = 0, right = 0, top = 0;
        Span<int> seq = stackalloc int[4];
        Span<PointF> rotVect = stackalloc PointF[4];
        float baseA = 1f, baseB = 0;
        PointF pt0 = points[0];
        float leftX = pt0.X, rightX = pt0.X, topY = pt0.Y, bottomY = pt0.Y;
        for (int i = 0; i < n; i++)
        {
            if (pt0.X < leftX)
            {
                leftX = pt0.X;
                left = i;
            }

            if (pt0.X > rightX)
            {
                rightX = pt0.X;
                right = i;
            }

            if (pt0.Y > topY)
            {
                topY = pt0.Y;
                top = i;
            }

            if (pt0.Y < bottomY)
            {
                bottomY = pt0.Y;
                bottom = i;
            }

            PointF pt = points[i + 1 < n ? i + 1 : 0];
            double dx = pt.X - pt0.X, dy = pt.Y - pt0.Y;
            vect[i] = new PointF((float)dx, (float)dy);
            invVectLength[i] = (float)(1.0 / Math.Sqrt((dx * dx) + (dy * dy)));
            pt0 = pt;
        }

        seq[0] = bottom;
        seq[1] = right;
        seq[2] = top;
        seq[3] = left;

        int bufLeft = 0, bufBottom = 0;
        float bufA = 0, bufWidth = 0, bufB = 0, bufHeight = 0;
        for (int k = 0; k < n; k++)
        {
            int mainElement = 0;
            rotVect[0] = vect[seq[0]];
            rotVect[1] = new PointF(vect[seq[1]].Y, -vect[seq[1]].X); // rotate90CW
            rotVect[2] = new PointF(-vect[seq[2]].X, -vect[seq[2]].Y); // rotate180
            rotVect[3] = new PointF(-vect[seq[3]].Y, vect[seq[3]].X); // rotate90CCW
            for (int i = 1; i < 4; i++)
            {
                if (FirstVecIsRight(rotVect[i], rotVect[mainElement]))
                {
                    mainElement = i;
                }
            }

            int pindex = seq[mainElement];
            float leadX = vect[pindex].X * invVectLength[pindex];
            float leadY = vect[pindex].Y * invVectLength[pindex];
            switch (mainElement)
            {
                case 0:
                    baseA = leadX;
                    baseB = leadY;
                    break;
                case 1:
                    baseA = leadY;
                    baseB = -leadX;
                    break;
                case 2:
                    baseA = -leadX;
                    baseB = -leadY;
                    break;
                default:
                    baseA = -leadY;
                    baseB = leadX;
                    break;
            }

            seq[mainElement] += 1;
            seq[mainElement] = seq[mainElement] == n ? 0 : seq[mainElement];

            float ddx = points[seq[1]].X - points[seq[3]].X;
            float ddy = points[seq[1]].Y - points[seq[3]].Y;
            float width = (ddx * baseA) + (ddy * baseB);
            ddx = points[seq[2]].X - points[seq[0]].X;
            ddy = points[seq[2]].Y - points[seq[0]].Y;
            float height = (-ddx * baseB) + (ddy * baseA);
            float area = width * height;
            if (area <= minarea)
            {
                minarea = area;
                bufLeft = seq[3];
                bufA = baseA;
                bufWidth = width;
                bufB = baseB;
                bufHeight = height;
                bufBottom = seq[0];
            }
        }

        float a1 = bufA, b1 = bufB, a2 = -bufB, b2 = bufA;
        float c1 = (a1 * points[bufLeft].X) + (points[bufLeft].Y * b1);
        float c2 = (a2 * points[bufBottom].X) + (points[bufBottom].Y * b2);
        float idet = 1f / ((a1 * b2) - (a2 * b1));
        float px = ((c1 * b2) - (c2 * b1)) * idet;
        float py = ((a1 * c2) - (a2 * c1)) * idet;
        return (new PointF(px, py), new PointF(a1 * bufWidth, b1 * bufWidth), new PointF(a2 * bufHeight, b2 * bufHeight));
    }

    /// <summary><c>cv2.minAreaRect(points)</c> on integer points (a contour).</summary>
    public static RotatedRect MinAreaRect(PointI[] points)
    {
        PointI[] hullI = ConvexHull(points);
        var hp = new PointF[hullI.Length];
        for (int i = 0; i < hp.Length; i++)
        {
            hp[i] = new PointF(hullI[i].X, hullI[i].Y);
        }

        int n = hp.Length;
        double angle = -Math.PI / 2;
        float cx = 0, cy = 0, w = 0, h = 0;
        if (n > 2)
        {
            (PointF o0, PointF o1, PointF o2) = RotatingCalipers(hp);
            cx = o0.X + ((o1.X + o2.X) * 0.5f);
            cy = o0.Y + ((o1.Y + o2.Y) * 0.5f);
            w = (float)Math.Sqrt(((double)o2.X * o2.X) + ((double)o2.Y * o2.Y));
            h = (float)Math.Sqrt(((double)o1.X * o1.X) + ((double)o1.Y * o1.Y));
            if (o1.X == 0f && o1.Y > 0f)
            {
                (w, h) = (h, w);
            }
            else
            {
                angle = -Math.Atan2(o1.X, o1.Y);
            }
        }
        else if (n == 2)
        {
            cx = (hp[0].X + hp[1].X) * 0.5f;
            cy = (hp[0].Y + hp[1].Y) * 0.5f;
            double dx = hp[0].X - hp[1].X, dy = hp[0].Y - hp[1].Y;
            w = 0;
            h = (float)Math.Sqrt((dx * dx) + (dy * dy));
            if (dx == 0)
            {
                (w, h) = (h, w);
            }
            else if (dy < 0)
            {
                angle = Math.Atan2(dy, dx);
                (w, h) = (h, w);
            }
            else if (dy > 0)
            {
                angle = -Math.Atan2(dx, dy);
            }
        }
        else if (n == 1)
        {
            cx = hp[0].X;
            cy = hp[0].Y;
        }

        return new RotatedRect(cx, cy, w, h, (float)(angle * 180 / Math.PI));
    }

    /// <summary><c>cv2.boxPoints(rect)</c> (<c>RotatedRect::points</c>).</summary>
    public static PointF[] BoxPoints(RotatedRect r)
    {
        double angle = r.Angle * Math.PI / 180.0;
        float b = (float)Math.Cos(angle) * 0.5f;
        float a = (float)Math.Sin(angle) * 0.5f;
        float ah = a * r.Height, aw = a * r.Width, bh = b * r.Height, bw = b * r.Width;
        return
        [
            new PointF(r.CenterX - ah - bw, r.CenterY + bh - aw),
            new PointF(r.CenterX + ah - bw, r.CenterY - bh - aw),
            new PointF(r.CenterX + ah + bw, r.CenterY - bh + aw),
            new PointF(r.CenterX - ah + bw, r.CenterY + bh + aw),
        ];
    }

    /// <summary>
    /// <c>cv2.getPerspectiveTransform(src, dst)</c> (the default <c>DECOMP_LU</c>): the 3 × 3 map
    /// (row-major) sending the four <paramref name="src"/> points to <paramref name="dst"/>.
    /// </summary>
    public static double[] PerspectiveTransform(ReadOnlySpan<PointF> src, ReadOnlySpan<PointF> dst)
    {
        var a = new double[64];
        var b = new double[8];
        for (int i = 0; i < 4; i++)
        {
            a[(i * 8) + 0] = a[((i + 4) * 8) + 3] = src[i].X;
            a[(i * 8) + 1] = a[((i + 4) * 8) + 4] = src[i].Y;
            a[(i * 8) + 2] = a[((i + 4) * 8) + 5] = 1;
            a[(i * 8) + 6] = -src[i].X * dst[i].X; // float products, as the C++ computes them
            a[(i * 8) + 7] = -src[i].Y * dst[i].X;
            a[((i + 4) * 8) + 6] = -src[i].X * dst[i].Y;
            a[((i + 4) * 8) + 7] = -src[i].Y * dst[i].Y;
            b[i] = dst[i].X;
            b[i + 4] = dst[i].Y;
        }

        // OpenCV falls back to an SVD of the homogeneous system when the LU solution's residual is
        // 1e-8 or more, which a quadrilateral of a text line never reaches; the LU solution is kept.
        LuSolve(a, b, 8);
        return [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 1.0];
    }

    /// <summary><c>LUImpl&lt;double&gt;</c> with one right-hand side (solution left in <paramref name="b"/>).</summary>
    private static bool LuSolve(double[] a, double[] b, int m)
    {
        const double Eps = 2.220446049250313e-16 * 100;
        for (int i = 0; i < m; i++)
        {
            int k = i;
            for (int j = i + 1; j < m; j++)
            {
                if (Math.Abs(a[(j * m) + i]) > Math.Abs(a[(k * m) + i]))
                {
                    k = j;
                }
            }

            if (Math.Abs(a[(k * m) + i]) < Eps)
            {
                return false;
            }

            if (k != i)
            {
                for (int j = i; j < m; j++)
                {
                    (a[(i * m) + j], a[(k * m) + j]) = (a[(k * m) + j], a[(i * m) + j]);
                }

                (b[i], b[k]) = (b[k], b[i]);
            }

            double d = -1 / a[(i * m) + i];
            for (int j = i + 1; j < m; j++)
            {
                double alpha = a[(j * m) + i] * d;
                for (k = i + 1; k < m; k++)
                {
                    a[(j * m) + k] += alpha * a[(i * m) + k];
                }

                b[j] += alpha * b[i];
            }
        }

        for (int i = m - 1; i >= 0; i--)
        {
            double s = b[i];
            for (int k = i + 1; k < m; k++)
            {
                s -= a[(i * m) + k] * b[k];
            }

            b[i] = s / a[(i * m) + i];
        }

        return true;
    }

    /// <summary><c>cv::invert</c> of a 3 × 3 double matrix (its closed form for n = 3), as <c>warpPerspective</c> calls it.</summary>
    public static double[] Invert3x3(ReadOnlySpan<double> m)
    {
        double[] s = m.ToArray();
        double S(int y, int x) => s[(y * 3) + x];
        double d = (S(0, 0) * ((S(1, 1) * S(2, 2)) - (S(1, 2) * S(2, 1))))
                   - (S(0, 1) * ((S(1, 0) * S(2, 2)) - (S(1, 2) * S(2, 0))))
                   + (S(0, 2) * ((S(1, 0) * S(2, 1)) - (S(1, 1) * S(2, 0))));
        var t = new double[9];
        if (d == 0)
        {
            return t;
        }

        d = 1.0 / d;
        t[0] = ((S(1, 1) * S(2, 2)) - (S(1, 2) * S(2, 1))) * d;
        t[1] = ((S(0, 2) * S(2, 1)) - (S(0, 1) * S(2, 2))) * d;
        t[2] = ((S(0, 1) * S(1, 2)) - (S(0, 2) * S(1, 1))) * d;
        t[3] = ((S(1, 2) * S(2, 0)) - (S(1, 0) * S(2, 2))) * d;
        t[4] = ((S(0, 0) * S(2, 2)) - (S(0, 2) * S(2, 0))) * d;
        t[5] = ((S(0, 2) * S(1, 0)) - (S(0, 0) * S(1, 2))) * d;
        t[6] = ((S(1, 0) * S(2, 1)) - (S(1, 1) * S(2, 0))) * d;
        t[7] = ((S(0, 1) * S(2, 0)) - (S(0, 0) * S(2, 1))) * d;
        t[8] = ((S(0, 0) * S(1, 1)) - (S(0, 1) * S(1, 0))) * d;
        return t;
    }
}
