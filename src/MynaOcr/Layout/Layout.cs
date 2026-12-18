using System.Text;
using MynaOcr.Core;

namespace MynaOcr;

/// <summary>
/// Port of <c>layout.py</c>: reading order (xy_cut, order_blocks with OrderNet), a block's segments in reading order,
/// and blocks_simple, the stand-in layout without a model. Options are their defaults: <c>MYNA_XY_RULE=widest</c>,
/// <c>MYNA_XY_COLGAP=0.15</c>, <c>MYNA_ROW_ORDER=1</c>, <c>MYNA_ORDER=learned</c>, <c>MYNA_ORDER_MAX=48</c>,
/// <c>MYNA_IMG_OBST=1</c>, <c>MYNA_HEAD_BAND=1</c>.
/// </summary>
public static partial class Layout
{
    public const double MinCut = 0.6;
    public const double XyColGap = 0.15;
    public const double ParaGap = 0.8;
    public const double ParaOverlap = 0.5;
    public const double SizeRatio = 1.3;
    public const double MarginBand = 0.07;
    public const double HeadSize = 1.2;
    public const int OrderMax = 48;

    /// <summary>A cut xy_cut made: the ids on either side, the axis (1: rows, 0: columns) and the band's width.</summary>
    public sealed record Split(List<int> First, List<int> Second, int Axis, double Width);

    /// <summary><c>rtl_text</c>: most letters are right-to-left (Hebrew, Arabic, ...).</summary>
    public static bool RtlText(IEnumerable<string> texts)
    {
        long n = 0, r = 0;
        foreach (string t in texts)
        {
            if (PyUnicode.IsAscii(t))
            {
                foreach (char c in t)
                    if (PyUnicode.IsAlpha(c)) n++;
                continue;
            }

            foreach (Rune c in t.EnumerateRunes())
            {
                if (!PyUnicode.IsAlpha(c.Value)) continue;
                n++;
                if (PyUnicode.Bidirectional(c.Value) is "R" or "AL") r++;
            }
        }

        return n > 0 && r > 0.5 * n;
    }

    /// <summary>
    /// <c>_leaf_order</c>: boxes xy_cut cannot cut further, read row by row (rows: boxes overlapping vertically by at
    /// least half the smaller height), each row left to right (right to left when rtl). Returns positions into b.
    /// </summary>
    private static List<int> LeafOrder(float[][] b, bool rtl)
    {
        int n = b.Length;
        var rows = new List<List<int>>();
        var band = new List<(double Y0, double Y1, double H)>();
        foreach (int i in Enumerable.Range(0, n).OrderBy(k => (b[k][1] + b[k][3]) / 2).ThenBy(k => b[k][0]))
        {
            double y0 = b[i][1], y1 = b[i][3];
            double h = Math.Max(y1 - y0, 1e-3);
            int best = -1;
            double bestOv = 0.0;
            for (int r = rows.Count - 1; r > Math.Max(-1, rows.Count - 4); r--)
            {
                var (r0, r1, rh) = band[r];
                double ov = Math.Min(y1, r1) - Math.Max(y0, r0);
                if (ov >= 0.5 * Math.Min(h, rh) && ov > bestOv)
                {
                    best = r;
                    bestOv = ov;
                }
            }

            if (best < 0)
            {
                rows.Add([i]);
                band.Add((y0, y1, h));
            }
            else
            {
                rows[best].Add(i);
                var m = rows[best];
                band[best] = (FastNp.Median(m.Select(k => b[k][1]).ToArray()), FastNp.Median(m.Select(k => b[k][3]).ToArray()),
                    FastNp.Median(m.Select(k => b[k][3] - b[k][1]).ToArray()));
            }
        }

        rows = [.. rows.OrderBy(m => (double)FastNp.Median(m.Select(k => (b[k][1] + b[k][3]) / 2).ToArray()))];
        var o = new List<int>(n);
        foreach (var m in rows) o.AddRange(rtl ? m.OrderBy(k => -b[k][2]) : m.OrderBy(k => b[k][0]));
        return o;
    }

    /// <summary>
    /// <c>xy_cut</c>: indices of boxes [N][4] in reading order (rtl: columns, and boxes along a row, right to left).
    /// <paramref name="splits"/>: when not null, each cut made is appended to it.
    /// </summary>
    public static List<int> XyCut(float[][] boxes, double unit, bool rtl = false, List<Split>? splits = null)
    {
        float gap = (float)Math.Max(MinCut * unit, 1.0);
        float cgap = (float)Math.Max(XyColGap * unit, 1.0);   // column cuts (a gutter can be narrow)

        List<int> Rec(List<int> ids)
        {
            if (ids.Count <= 1) return ids;
            float[][] b = [.. ids.Select(i => boxes[i])];
            bool found = false;
            float bestScore = 0, bestPos = 0;
            int bestAxis = 0;
            foreach (int axis in (ReadOnlySpan<int>)[1, 0])
            {
                int[] order = [.. Enumerable.Range(0, b.Length).OrderBy(k => b[k][axis])];
                float reach = float.NegativeInfinity;
                float g = axis == 1 ? gap : cgap;
                foreach (int k in order)
                {
                    float lo = b[k][axis];
                    if (reach > float.NegativeInfinity && lo - reach >= g)
                    {
                        float w = lo - reach;
                        float score = axis == 1 ? w : w * 0.999f;
                        if (!found || score > bestScore)
                        {
                            found = true;
                            bestScore = score;
                            bestAxis = axis;
                            bestPos = (reach + lo) / 2;
                        }
                    }

                    reach = MathF.Max(reach, b[k][axis + 2]);
                }
            }

            if (!found) return [.. LeafOrder(b, rtl).Select(i => ids[i])];
            var first = new List<int>();
            var second = new List<int>();
            for (int k = 0; k < b.Length; k++)
                ((b[k][bestAxis] + b[k][bestAxis + 2]) / 2 < bestPos ? first : second).Add(ids[k]);
            if (first.Count == 0 || second.Count == 0) return [.. LeafOrder(b, rtl).Select(i => ids[i])];
            splits?.Add(new Split(first, second, bestAxis, bestScore));
            return rtl && bestAxis == 0 ? [.. Rec(second), .. Rec(first)] : [.. Rec(first), .. Rec(second)];
        }

        return Rec([.. Enumerable.Range(0, boxes.Length)]);
    }

    /// <summary>
    /// <c>segs_in_order</c>: a block's segments in reading order: by text line (a new row where the vertical centre steps
    /// down by at least half the block's median text size), then left to right (right to left when most letters are).
    /// </summary>
    public static List<int> SegsInOrder(IReadOnlyList<Seg> segs, IReadOnlyList<int> ids)
    {
        float sgn = RtlText(ids.Select(i => segs[i].Text)) ? -1f : 1f;
        float XKey(int i) => sgn * (sgn < 0 ? segs[i].Box[2] : segs[i].Box[0]);
        if (ids.Count < 2) return [.. ids];
        float unit = (float)Math.Max(Np.Median([.. ids.Select(i => (double)segs[i].Size)]) * 0.5, 1.0);
        float Cy(int i) => (segs[i].Box[1] + segs[i].Box[3]) / 2;
        List<int> byY = [.. ids.OrderBy(Cy).ThenBy(XKey)];
        var rows = new List<List<int>>();
        var cur = new List<int> { byY[0] };
        float last = Cy(byY[0]);
        foreach (int i in byY.Skip(1))
        {
            if (Cy(i) - last >= unit)
            {
                rows.Add(cur);
                cur = [];
            }

            cur.Add(i);
            last = Cy(i);
        }

        rows.Add(cur);
        return [.. rows.SelectMany(r => r.OrderBy(XKey))];
    }

    /// <summary><c>_uf</c>: union-find (find with path halving, join to the smaller root).</summary>
    private sealed class UnionFind(int n)
    {
        private readonly int[] _p = [.. Enumerable.Range(0, n)];

        public int Find(int a)
        {
            while (_p[a] != a)
            {
                _p[a] = _p[_p[a]];
                a = _p[a];
            }

            return a;
        }

        public void Join(int a, int b)
        {
            int ra = Find(a), rb = Find(b);
            if (ra != rb) _p[Math.Max(ra, rb)] = Math.Min(ra, rb);
        }
    }

    /// <summary><c>blocks_simple</c>: blocks without a layout model (paragraphs by gap / overlap / size, margin furniture,
    /// one-line headings in larger or bold type).</summary>
    public static List<Block> BlocksSimple(IReadOnlyList<Seg> segs, int W, int H)
    {
        int n = segs.Count;
        if (n == 0) return [];
        var uf = new UnionFind(n);
        float[][] b = [.. segs.Select(s => s.Box)];
        float[] size = [.. segs.Select(s => (float)Math.Max(s.Size, 1.0))];
        int[] q = [.. segs.Select(s => s.Quarter)];
        for (int i = 0; i < n; i++)
        {
            if (q[i] != 0) continue;
            for (int j = 0; j < n; j++)
            {
                if (j == i || q[j] != 0 || b[j][1] <= b[i][1]) continue;
                float g = b[j][1] - b[i][3];
                float s = MathF.Max(size[i], size[j]);
                if (g > 0.8f * s || g < -0.3f * s) continue;
                if (MathF.Max(size[i], size[j]) / MathF.Min(size[i], size[j]) > 1.3f) continue;
                float ov = MathF.Min(b[i][2], b[j][2]) - MathF.Max(b[i][0], b[j][0]);
                if (ov < 0.5f * MathF.Min(b[i][2] - b[i][0], b[j][2] - b[j][0])) continue;
                uf.Join(i, j);
            }
        }

        var groups = new Dictionary<int, List<int>>();
        var keys = new List<int>();
        for (int i = 0; i < n; i++)
        {
            int r = uf.Find(i);
            if (!groups.TryGetValue(r, out var l))
            {
                groups[r] = l = [];
                keys.Add(r);
            }

            l.Add(i);
        }

        float[] upright = [.. Enumerable.Range(0, n).Where(i => q[i] == 0).Select(i => size[i])];
        double med = upright.Length > 0 ? FastNp.Median(upright) : FastNp.Median(size);
        var o = new List<Block>();
        foreach (int key in keys)
        {
            List<int> g = SegsInOrder(segs, groups[key]);
            float[] box = Box.Union(g.Select(i => segs[i].Box));
            string label = "text";
            int lines = g.Select(i => segs[i].Line).Distinct().Count();
            if ((box[3] <= (float)(MarginBand * H) || box[1] >= (float)((1 - MarginBand) * H)) && lines <= 2)
            {
                label = "page_furniture";
            }
            else if (lines == 1 && segs[g[0]].Quarter == 0)
            {
                double sz = Np.Median([.. g.Select(i => (double)segs[i].Size)]);
                string txt = string.Join(" ", g.Select(i => segs[i].Text));
                double bold = Np.Mean([.. g.Select(i => (double)segs[i].Bold)]);
                if ((sz >= HeadSize * med || bold >= 0.8) && Np.Len(txt) <= 120 && Np.Cps(txt).Any(PyUnicode.IsAlpha)) label = "heading";
            }

            o.Add(new Block(label, g, box));
        }

        return o;
    }

    /// <summary>
    /// <c>_obstacles</c>: picture boxes that stand in the text flow: 1 % .. 40 % of the page (not a background), at most
    /// 10 % of their area under text.
    /// </summary>
    private static List<float[]> Obstacles(IReadOnlyList<float[]>? obstacles, IReadOnlyList<Seg> segs, double W, double H)
    {
        var keep = new List<float[]>();
        if (obstacles is null || obstacles.Count == 0 || W == 0 || H == 0) return keep;
        foreach (float[] b in obstacles)
        {
            double a = Math.Max(0.0, (double)(b[2] - b[0])) * Math.Max(0.0, (double)(b[3] - b[1]));
            if (!(0.01 * W * H <= a && a <= 0.40 * W * H)) continue;
            if (segs.Count > 0)
            {
                var prod = new float[segs.Count];
                for (int i = 0; i < segs.Count; i++)
                {
                    float[] s = segs[i].Box;
                    float iw = MathF.Max(MathF.Min(s[2], b[2]) - MathF.Max(s[0], b[0]), 0);
                    float ih = MathF.Max(MathF.Min(s[3], b[3]) - MathF.Max(s[1], b[1]), 0);
                    prod[i] = iw * ih;
                }

                if ((double)Pipeline.Py.PairwiseSum(prod) > 0.10 * a) continue;
            }

            keep.Add(b);
        }

        return keep;
    }

    /// <summary>
    /// <c>order_blocks</c>: reading order: furniture at the top first and at the bottom last, the body by xy_cut, or by
    /// OrderNet (<paramref name="net"/>) given xy_cut's order as a feature (xy_cut stays on fewer than three body blocks,
    /// more than ORDER_MAX, or any error); then a heading moves before same-band text beside it and top furniture beside
    /// a heading follows that heading.
    /// </summary>
    public static List<Block> OrderBlocks(List<Block> blocks, IReadOnlyList<Seg> segs, double W = 0, double H = 0, OrderNet? net = null,
        IReadOnlyList<float[]>? obstacles = null)
    {
        if (blocks.Count == 0) return blocks;
        List<double> sizes = [.. blocks.SelectMany(bl => bl.Segs).Select(i => (double)segs[i].Size)];
        double unit = sizes.Count > 0 ? Np.Median(sizes) : 10.0;
        float medTop = FastNp.Median(blocks.Select(x => x.Box[1]).ToArray());
        List<Block> top = [.. blocks.Where(bl => bl.Label == "page_furniture" && bl.Box[1] < medTop)];
        List<Block> bottom = [.. blocks.Where(bl => bl.Label == "page_furniture" && !top.Contains(bl))];
        List<Block> body = [.. blocks.Where(bl => bl.Label != "page_furniture")];
        bool rtl = RtlText(segs.Select(s => s.Text));
        var splits = new List<Split>();
        List<float[]> ob = body.Count > 0 ? Obstacles(obstacles, segs, W, H) : [];
        List<int> order;
        if (ob.Count > 0)
        {
            int nb = body.Count;
            float[][] allb = [.. body.Select(bl => bl.Box), .. ob];
            var raw = new List<Split>();
            order = [.. XyCut(allb, unit, rtl, raw).Where(i => i < nb)];
            foreach (Split s in raw)
            {
                List<int> f2 = [.. s.First.Where(i => i < nb)], s2 = [.. s.Second.Where(i => i < nb)];
                if (f2.Count > 0 && s2.Count > 0) splits.Add(new Split(f2, s2, s.Axis, s.Width));
            }
        }
        else
        {
            order = body.Count > 0 ? XyCut([.. body.Select(bl => bl.Box)], unit, rtl, splits) : [];
        }

        if (net is not null && body.Count >= OrderNet.MinBlocks && body.Count <= OrderMax)
        {
            try
            {
                order = Learned(net, body, segs, W, H, unit, rtl, order, splits);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                // any failure keeps xy_cut's order
            }
        }

        order = HeadingFirst(body, order, rtl);
        List<Block> seq = [.. order.Select(i => body[i])];
        var (top2, seq2) = FurnitureAfterHeading([.. top.OrderBy(bl => bl.Box[1]).ThenBy(bl => bl.Box[0])], seq, rtl);
        return [.. top2, .. seq2, .. bottom.OrderBy(bl => bl.Box[1]).ThenBy(bl => bl.Box[0])];
    }

    /// <summary><c>_beside</c>: pb shares hb's row and lies wholly on its reading-later side.</summary>
    private static bool Beside(float[] hb, float[] pb, bool rtl)
    {
        float ov = MathF.Min(hb[3], pb[3]) - MathF.Max(hb[1], pb[1]);
        if (ov < 0.5f * MathF.Min(hb[3] - hb[1], pb[3] - pb[1])) return false;
        return rtl ? pb[2] <= hb[0] + 2 : pb[0] >= hb[2] - 2;
    }

    /// <summary><c>_furniture_after_heading</c>: a top page-furniture block beside a body heading is read right after
    /// that heading.</summary>
    private static (List<Block> Top, List<Block> Seq) FurnitureAfterHeading(List<Block> top, List<Block> seq, bool rtl)
    {
        List<Block> heads = [.. seq.Where(b => b.Label == "heading")];
        var keep = new List<Block>();
        var moved = new Dictionary<Block, List<Block>>(ReferenceEqualityComparer.Instance);
        foreach (Block f in top)
        {
            Block? h = heads.FirstOrDefault(h => Beside(h.Box, f.Box, rtl));
            if (h is null)
            {
                keep.Add(f);
            }
            else
            {
                if (!moved.TryGetValue(h, out var l)) moved[h] = l = [];
                l.Add(f);
            }
        }

        if (moved.Count == 0) return (top, seq);
        var o = new List<Block>();
        foreach (Block b in seq)
        {
            o.Add(b);
            if (moved.TryGetValue(b, out var l)) o.AddRange(l);
        }

        return (keep, o);
    }

    /// <summary><c>_heading_first</c>: a heading read after text that shares its row and stands beside it, on its
    /// reading-later side, moves ahead of that text.</summary>
    private static List<int> HeadingFirst(List<Block> body, List<int> order, bool rtl)
    {
        var o = new List<int>(order);
        foreach (int h in order.Where(i => body[i].Label == "heading").ToList())
        {
            int j = o.IndexOf(h);
            float[] hb = body[h].Box;
            int k = j;
            while (k > 0)
            {
                int p = o[k - 1];
                float[] pb = body[p].Box;
                if (body[p].Label == "heading") break;
                float ov = MathF.Min(hb[3], pb[3]) - MathF.Max(hb[1], pb[1]);
                if (ov < 0.5f * MathF.Min(hb[3] - hb[1], pb[3] - pb[1])) break;
                bool beside = rtl ? pb[2] <= hb[0] + 2 : pb[0] >= hb[2] - 2;
                if (!beside) break;
                k--;
            }

            if (k < j)
            {
                o.RemoveAt(j);
                o.Insert(k, h);
            }
        }

        return o;
    }

    /// <summary><c>_learned</c>: OrderNet's order of the body blocks (xy_cut's when the net's is not a permutation).</summary>
    private static List<int> Learned(OrderNet net, List<Block> body, IReadOnlyList<Seg> segs, double W, double H, double unit, bool rtl,
        List<int> xyorder, List<Split> splits)
    {
        float[][] boxes = [.. body.Select(bl => bl.Box)];
        if (W == 0 || H == 0)
        {
            W = boxes.Max(b => b[2]) * 1.08;
            H = boxes.Max(b => b[3]) * 1.08;
        }

        var nl = new List<int>();
        var nc = new List<int>();
        var ms = new List<double>();
        var tx = new List<string>();
        foreach (Block bl in body)
        {
            List<Seg> ss = [.. bl.Segs.Select(i => segs[i])];
            tx.Add(Np.Prefix(string.Join(" ", ss.Select(s => s.Text)), 20));
            nl.Add(ss.Count > 0 && ss.All(s => s.Line >= 0) ? ss.Select(s => s.Line).Distinct().Count() : ss.Count);
            nc.Add(ss.Sum(s => Np.Len(s.Text)));
            ms.Add(ss.Count > 0 ? Np.Mean([.. ss.Select(s => (double)s.Size)]) : 0.0);
        }

        List<int> o = net.Order(boxes, [.. body.Select(bl => bl.Label)], nl, nc, ms, W, H, unit, rtl, xyorder, splits, tx);
        return o.Order().SequenceEqual(Enumerable.Range(0, body.Count)) ? o : xyorder;
    }
}
