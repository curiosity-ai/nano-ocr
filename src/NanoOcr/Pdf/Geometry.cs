using XRay.Pdf.Graphics;

namespace NanoOcr.Pdf;

/// <summary>A point in float32, the arithmetic PDFium's text page was written in (its thresholds are compared in it).</summary>
internal readonly record struct PointF(float X, float Y)
{
    public static PointF operator +(PointF a, PointF b) => new(a.X + b.X, a.Y + b.Y);
    public static PointF operator -(PointF a, PointF b) => new(a.X - b.X, a.Y - b.Y);
}

/// <summary>A rectangle in PDF coordinates (y up); not normalized, as PDFium's <c>CFX_FloatRect</c>.</summary>
internal struct RectF(float left, float bottom, float right, float top)
{
    public float Left = left, Bottom = bottom, Right = right, Top = top;

    public readonly float Width => Right - Left;
    public readonly float Height => Top - Bottom;
    public readonly bool IsEmpty => Left >= Right || Bottom >= Top;

    public readonly RectF Normalized() =>
        new(Math.Min(Left, Right), Math.Min(Bottom, Top), Math.Max(Left, Right), Math.Max(Bottom, Top));

    /// <summary>The common part, all zero when there is none.</summary>
    public readonly RectF Intersect(RectF other)
    {
        RectF a = Normalized(), b = other.Normalized();
        var r = new RectF(Math.Max(a.Left, b.Left), Math.Max(a.Bottom, b.Bottom), Math.Min(a.Right, b.Right), Math.Min(a.Top, b.Top));
        return r.Left > r.Right || r.Bottom > r.Top ? default : r;
    }

    public readonly RectF Union(RectF other)
    {
        RectF a = Normalized(), b = other.Normalized();
        return new RectF(Math.Min(a.Left, b.Left), Math.Min(a.Bottom, b.Bottom), Math.Max(a.Right, b.Right), Math.Max(a.Top, b.Top));
    }

    public readonly bool Contains(PointF p)
    {
        RectF n = Normalized();
        return p.X <= n.Right && p.X >= n.Left && p.Y <= n.Top && p.Y >= n.Bottom;
    }

    public void Include(float x, float y)
    {
        Left = Math.Min(Left, x);
        Bottom = Math.Min(Bottom, y);
        Right = Math.Max(Right, x);
        Top = Math.Max(Top, y);
    }

    public readonly RectF Inflated(float d) => new(Left - d, Bottom - d, Right + d, Top + d);
}

/// <summary>An affine map in float32: x' = A x + C y + E, y' = B x + D y + F.</summary>
internal readonly record struct MatrixF(float A, float B, float C, float D, float E, float F)
{
    public static readonly MatrixF Identity = new(1, 0, 0, 1, 0, 0);

    public static MatrixF From(in Matrix m) => new((float)m.A, (float)m.B, (float)m.C, (float)m.D, (float)m.E, (float)m.F);

    public bool IsIdentity => this == Identity;

    public PointF Transform(PointF p) => new(A * p.X + C * p.Y + E, B * p.X + D * p.Y + F);

    public RectF Transform(RectF r)
    {
        PointF a = Transform(new PointF(r.Left, r.Top)), b = Transform(new PointF(r.Left, r.Bottom));
        PointF c = Transform(new PointF(r.Right, r.Top)), d = Transform(new PointF(r.Right, r.Bottom));
        return new RectF(
            Math.Min(Math.Min(a.X, b.X), Math.Min(c.X, d.X)), Math.Min(Math.Min(a.Y, b.Y), Math.Min(c.Y, d.Y)),
            Math.Max(Math.Max(a.X, b.X), Math.Max(c.X, d.X)), Math.Max(Math.Max(a.Y, b.Y), Math.Max(c.Y, d.Y)));
    }

    public float XUnit => B == 0 ? Math.Abs(A) : A == 0 ? Math.Abs(B) : MathF.Sqrt(A * A + B * B);
    public float YUnit => C == 0 ? Math.Abs(D) : D == 0 ? Math.Abs(C) : MathF.Sqrt(C * C + D * D);

    /// <summary>A distance scaled by the mean of the two axes' scales.</summary>
    public float Distance(float d) => d * (XUnit + YUnit) / 2;

    public float XDistance(float dx) => MathF.Sqrt(A * dx * (A * dx) + B * dx * (B * dx));

    /// <summary>The inverse, or the identity for a singular matrix.</summary>
    public MatrixF Inverse()
    {
        float det = A * D - B * C;
        if (det == 0) return Identity;
        float j = -det;
        return new MatrixF(D / det, B / j, C / j, A / det, (C * F - D * E) / det, (A * F - B * E) / j);
    }
}

/// <summary>The bounding box of a painted path, control points and line width included, by PDFium's rules
/// (<c>CFX_Path::GetBoundingBox</c>, <c>GetBoundingBoxForStrokePath</c>; BSD-3-Clause, see NOTICE). The checkbox and rule
/// passes compare these boxes with fixed sizes, so the stroke allowance (a whole line width on each side) is kept.</summary>
internal static class PathBounds
{
    public static RectF Of(List<PathPoint> pts, bool stroke, float width, in MatrixF m)
    {
        RectF r = stroke && width != 0 ? Stroked(pts, width) : Plain(pts);
        r = m.Transform(r);
        return stroke && width == 0 ? r.Inflated(0.5f) : r;
    }

    private static RectF Plain(List<PathPoint> pts)
    {
        var r = new RectF(pts[0].X, pts[0].Y, pts[0].X, pts[0].Y);
        foreach (PathPoint p in pts) r.Include(p.X, p.Y);
        return r;
    }

    private static RectF Stroked(List<PathPoint> pts, float hw)
    {
        var rect = new RectF(100000f, 100000f, -100000f, -100000f);
        int n = pts.Count;
        for (int i = 0; i < n; i++)
        {
            int start, end;
            if (pts[i].Kind == PathPointKind.Move)
            {
                if (i + 1 == n)
                {
                    if (pts[i].Close) rect.Include(pts[i].X, pts[i].Y);
                    break;
                }

                (start, end) = (i + 1, i);
            }
            else
            {
                if (pts[i].Kind == PathPointKind.Curve && !pts[i].Close && i + 2 < n)
                {
                    rect.Include(pts[i].X, pts[i].Y);
                    rect.Include(pts[i + 1].X, pts[i + 1].Y);
                    i += 2;
                }

                if (i + 1 < n && pts[i + 1].Kind != PathPointKind.Move)
                {
                    Join(ref rect, pts[i - 1], pts[i], pts[i + 1], hw);
                    continue;
                }

                (start, end) = (i - 1, i);
            }

            End(ref rect, pts[start], pts[end], hw);
        }

        return rect;
    }

    private static void End(ref RectF rect, PathPoint s, PathPoint e, float hw)
    {
        if (s.X == e.X)
        {
            if (s.Y == e.Y)
            {
                rect.Include(e.X + hw, e.Y + hw);
                rect.Include(e.X - hw, e.Y - hw);
                return;
            }

            float y = e.Y < s.Y ? e.Y - hw : e.Y + hw;
            rect.Include(e.X + hw, y);
            rect.Include(e.X - hw, y);
            return;
        }

        if (s.Y == e.Y)
        {
            float x = e.X < s.X ? e.X - hw : e.X + hw;
            rect.Include(x, e.Y + hw);
            rect.Include(x, e.Y - hw);
            return;
        }

        float dx = e.X - s.X, dy = e.Y - s.Y;
        float ll = MathF.Sqrt(dx * dx + dy * dy);
        float mx = e.X + hw * dx / ll, my = e.Y + hw * dy / ll;
        float dx1 = hw * dy / ll, dy1 = hw * dx / ll;
        rect.Include(mx - dx1, my + dy1);
        rect.Include(mx + dx1, my - dy1);
    }

    private static void Join(ref RectF rect, PathPoint s, PathPoint m, PathPoint e, float hw)
    {
        const float twentieth = 1.0f / 20;
        bool sv = Math.Abs(s.X - m.X) < twentieth, ev = Math.Abs(m.X - e.X) < twentieth;
        if (sv && ev)
        {
            float y = m.Y + hw * (m.Y > s.Y ? 1 : -1);
            rect.Include(m.X + hw, y);
            rect.Include(m.X - hw, y);
            return;
        }

        float sk = 0, sc = 0, sdc = 0, ek = 0, ec = 0, edc = 0;
        if (!sv)
        {
            float dx = s.X - m.X, dy = s.Y - m.Y;
            sk = (m.Y - s.Y) / (m.X - s.X);
            sc = m.Y - sk * m.X;
            sdc = Math.Abs(hw * MathF.Sqrt(dx * dx + dy * dy) / dx);
        }

        if (!ev)
        {
            float dx = e.X - m.X, dy = e.Y - m.Y;
            ek = dy / dx;
            ec = m.Y - ek * m.X;
            edc = Math.Abs(hw * MathF.Sqrt(dx * dx + dy * dy) / dx);
        }

        if (sv)
        {
            float x = s.X + (e.X < s.X ? hw : -hw);
            rect.Include(x, ek * x + ec + (s.Y < ek * s.X + ec ? edc : -edc));
            return;
        }

        if (ev)
        {
            float x = e.X + (s.X < e.X ? hw : -hw);
            rect.Include(x, sk * x + sc + (e.Y < sk * e.X + sc ? sdc : -sdc));
            return;
        }

        if (Math.Abs(sk - ek) < twentieth)
        {
            if ((m.X > s.X) == (e.X > m.X)) End(ref rect, m, e, hw);
            else End(ref rect, s, m, hw);
            return;
        }

        float so = sc + (e.Y < sk * e.X + sc ? sdc : -sdc);
        float eo = ec + (s.Y < ek * s.X + ec ? edc : -edc);
        float jx = (eo - so) / (sk - ek);
        rect.Include(jx, sk * jx + so);
    }
}
