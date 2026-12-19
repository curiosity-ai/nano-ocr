using System.Diagnostics;
using NanoOcr.Imaging;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>
/// Not in Python: the sideways fallback (<see cref="NanoOcrOptions.SidewaysFallback"/>). NanoOCR turns a scanned page as a
/// whole, so a page with an upright running head and a table printed a quarter turn (a landscape table in a portrait
/// journal) is read upright and its table comes out as nothing or as noise. In the spirit of the text-layer pages'
/// <c>_two_frames</c>: when the upright reading leaves a large inked region with no lines on it, the region is probed a
/// quarter turn each way with the same recognizer-confidence test <c>orient</c> uses, and when one direction reads
/// clearly better the region is read in that frame, laid out there, and its lines and blocks are mapped back and ordered
/// with the rest of the page. The upright lines the new ones cover are dropped (they were the region read sideways).
/// </summary>
public sealed partial class Converter
{
    /// <summary>The sideways fallback's thresholds.</summary>
    public static class Sideways
    {
        /// <summary>A grid cell is this share of the page's long side.</summary>
        public const double CellShare = 1.0 / 120;

        /// <summary>Inked cells this many cells apart are one region, and the region is read with this many cells of margin.</summary>
        public const int Reach = 4;

        /// <summary>A pixel below this level is ink.</summary>
        public const int InkLevel = 128;

        /// <summary>A cell is inked when this share of its pixels is ink.</summary>
        public const double CellInk = 0.01;

        /// <summary>The unread region's inked cells must be this share of the page's cells…</summary>
        public const double MinInkShare = 0.04;

        /// <summary>…and its box this share of the page.</summary>
        public const double MinBoxShare = 0.15;

        /// <summary>The quarter-turned reading needs this many lines…</summary>
        public const int MinLines = 4;

        /// <summary>…this mean confidence (the probe of <c>orient</c>)…</summary>
        public const double MinConf = 0.8;

        /// <summary>…and to beat the region read upright by this much.</summary>
        public const double Margin = 0.15;

        /// <summary>A line of the turned region is kept at this confidence.</summary>
        public const double SideConf = 0.85;

        /// <summary>A line narrower than twice its height covers its cells only at this confidence (and an upright line
        /// in the region below it is dropped once the region is read).</summary>
        public const double SureLine = 0.9;

        /// <summary>An upright line whose box is this much covered by the new lines is dropped.</summary>
        public const double Covered = 0.3;
    }

    /// <summary>An unread region: the box to read (with a margin) and the inked cells' own box, in pixels (x0, y0, x1, y1).</summary>
    public readonly record struct UnreadArea(int[] Box, int[] Core);

    /// <summary>The largest inked region of an upright page that no line covers, or null when there is none large enough.</summary>
    public static UnreadArea? UnreadRegion(GrayImage gray, IReadOnlyList<Seg> segs)
    {
        int W = gray.Width, H = gray.Height;
        int cell = System.Math.Max(8, (int)(System.Math.Max(W, H) * Sideways.CellShare));
        int gw = (W + cell - 1) / cell, gh = (H + cell - 1) / cell;
        var ink = new int[gw * gh];
        for (int y = 0; y < H; y++)
        {
            ReadOnlySpan<byte> row = gray.Row(y);
            int gy = y / cell * gw;
            for (int x = 0; x < W; x++)
                if (row[x] < Sideways.InkLevel) ink[gy + x / cell]++;
        }

        var cand = new bool[gw * gh];
        int need = System.Math.Max(1, (int)(Sideways.CellInk * cell * cell));
        for (int i = 0; i < cand.Length; i++) cand[i] = ink[i] >= need;
        foreach (Seg s in segs)
        {
            // a line covers its cells when it is one: wider than tall, or a sure reading of a few characters (a region
            // read the wrong way comes out as short, unsure fragments, which must not hide it)
            float[] b = s.Box;
            if (!(b[2] - b[0] >= 2 * (b[3] - b[1]) || (s.Conf >= Sideways.SureLine && PipelineOps.Len(s.Text) >= 3))) continue;
            float h = b[3] - b[1], m = 0.5f * h;
            int cx0 = System.Math.Max(0, (int)((b[0] - m) / cell)), cx1 = System.Math.Min(gw - 1, (int)((b[2] + m) / cell));
            int cy0 = System.Math.Max(0, (int)((b[1] - m) / cell)), cy1 = System.Math.Min(gh - 1, (int)((b[3] + m) / cell));
            for (int cy = cy0; cy <= cy1; cy++)
                for (int cx = cx0; cx <= cx1; cx++) cand[cy * gw + cx] = false;
        }

        // components of unread inked cells, Reach cells apart still one region (a table's cells sit between its rules, its
        // caption a line away)
        var label = new int[gw * gh];
        int best = 0, bestCount = 0;
        int[] bestBox = [];
        var stack = new Stack<int>();
        int next = 0;
        for (int i = 0; i < cand.Length; i++)
        {
            if (!cand[i] || label[i] != 0) continue;
            label[i] = ++next;
            stack.Push(i);
            int count = 0, x0 = gw, y0 = gh, x1 = -1, y1 = -1;
            while (stack.Count > 0)
            {
                int c = stack.Pop();
                int cx = c % gw, cy = c / gw;
                count++;
                x0 = System.Math.Min(x0, cx); x1 = System.Math.Max(x1, cx);
                y0 = System.Math.Min(y0, cy); y1 = System.Math.Max(y1, cy);
                for (int dy = -Sideways.Reach; dy <= Sideways.Reach; dy++)
                    for (int dx = -Sideways.Reach; dx <= Sideways.Reach; dx++)
                    {
                        int nx = cx + dx, ny = cy + dy;
                        if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
                        int n = ny * gw + nx;
                        if (!cand[n] || label[n] != 0) continue;
                        label[n] = next;
                        stack.Push(n);
                    }
            }

            if (count > bestCount)
            {
                best = next;
                bestCount = count;
                bestBox = [x0, y0, x1, y1];
            }
        }

        if (best == 0 || bestCount < Sideways.MinInkShare * gw * gh) return null;
        int bx0 = bestBox[0] * cell, by0 = bestBox[1] * cell;
        int bx1 = System.Math.Min(W, (bestBox[2] + 1) * cell), by1 = System.Math.Min(H, (bestBox[3] + 1) * cell);
        if ((double)(bx1 - bx0) * (by1 - by0) < Sideways.MinBoxShare * W * H) return null;
        int pad = Sideways.Reach * cell;
        return new UnreadArea([System.Math.Max(0, bx0 - pad), System.Math.Max(0, by0 - pad), System.Math.Min(W, bx1 + pad), System.Math.Min(H, by1 + pad)],
            [bx0, by0, bx1, by1]);
    }

    private static GrayImage CropImage(GrayImage g, int x0, int y0, int x1, int y1)
    {
        var c = new GrayImage(x1 - x0, y1 - y0);
        for (int y = y0; y < y1; y++) g.Row(y).Slice(x0, x1 - x0).CopyTo(c.Row(y - y0));
        return c;
    }

    /// <summary>
    /// The fallback on an upright page already read (<paramref name="page"/>, in <paramref name="gray"/>'s frame): the page
    /// with the quarter-turned region's lines and blocks added, or <paramref name="page"/> itself when nothing qualifies.
    /// </summary>
    private Page SidewaysPass(GrayImage gray, Page page, Dictionary<string, double> t)
    {
        long t0 = Stopwatch.GetTimestamp();
        try
        {
            if (UnreadRegion(gray, page.Segs) is not { } region) return page;
            int[] r = region.Box, core = region.Core;
            t["sideways_region"] = 1;
            GrayImage crop = CropImage(gray, r[0], r[1], r[2], r[3]);
            List<Line> lines0 = Det.Run(crop);
            double c0 = lines0.Count > 0 ? SampleConf(crop, lines0, 0.0).C0 : 0.0;
            GrayImage g1 = PdfPage.Rot90(crop, 1);
            List<Line> lines1 = Det.Run(g1);
            if (lines1.Count < Sideways.MinLines) return page;
            var (c1, c3) = SampleConf(g1, lines1);
            int q = c1 >= c3 ? 1 : 3;
            double cq = System.Math.Max(c1, c3);
            if (cq < Sideways.MinConf || cq - c0 < Sideways.Margin) return page;
            GrayImage gq = q == 1 ? g1 : PdfPage.Rot90(crop, 3);
            // lines read with less confidence are text turned the other way (a margin running the opposite direction)
            List<Seg> side = [.. OcrSegments(gq, lines: q == 1 ? lines1 : null).Where(s => s.Conf >= Sideways.SideConf)];
            if (side.Count < Sideways.MinLines) return page;
            _inl = null;
            List<Block> sblocks = Layout.OrderBlocks(Blocks(gq, side, t, null), side, gq.Width, gq.Height, Order);

            int back = (4 - q) % 4, Wq = gq.Width, Hq = gq.Height;
            float ox = r[0], oy = r[1];
            float[] Map(float[] b)
            {
                float[] o = PdfPage.TurnBox(b, back, Wq, Hq);
                o[0] += ox; o[2] += ox; o[1] += oy; o[3] += oy;
                return o;
            }

            foreach (Seg s in side)
            {
                s.Box = Map(s.Box);
                s.Words = [.. s.Words.Select(w => new Word(Map(w.Box), w.Text))];
                if (s.WSpaced is { } ws) s.WSpaced = [.. ws.Select(w => new Word(Map(w.Box), w.Text))];
                if (s.Alt is { } alt) s.Alt = (alt.Text, [.. alt.Words.Select(w => new Word(Map(w.Box), w.Text))]);
                s.WLoose = [];
                s.Quarter = q;
                s.Line += 100_000;
            }

            // the upright lines the new ones cover were the region read the wrong way
            var keep = new List<int>();
            var remap = new int[page.Segs.Count];
            for (int i = 0; i < page.Segs.Count; i++)
            {
                float[] b = page.Segs[i].Box;
                double area = System.Math.Max((b[2] - b[0]) * (double)(b[3] - b[1]), 1e-6), cov = 0;
                foreach (Seg s in side)
                {
                    double ix = System.Math.Min(b[2], s.Box[2]) - System.Math.Max(b[0], s.Box[0]);
                    double iy = System.Math.Min(b[3], s.Box[3]) - System.Math.Max(b[1], s.Box[1]);
                    if (ix > 0 && iy > 0) cov += ix * iy;
                }

                float mx = (b[0] + b[2]) / 2, my = (b[1] + b[3]) / 2;
                bool inside = mx >= core[0] && mx <= core[2] && my >= core[1] && my <= core[3];
                remap[i] = cov / area >= Sideways.Covered || (inside && page.Segs[i].Conf < Sideways.SureLine) ? -1 : keep.Count;
                if (remap[i] >= 0) keep.Add(i);
            }

            List<Seg> segs = [.. keep.Select(i => page.Segs[i])];
            var blocks = new List<Block>();
            foreach (Block b in page.Blocks)
            {
                List<int> ids = [.. b.Segs.Where(i => remap[i] >= 0).Select(i => remap[i])];
                if (ids.Count == 0 && b.Segs.Count > 0) continue;
                if (ids.Count != b.Segs.Count && b.Label == "table") b.Html = null;
                b.Segs = ids;
                blocks.Add(b);
            }

            int n = segs.Count;
            foreach (Block b in sblocks)
            {
                b.Box = Map(b.Box);
                b.Segs = [.. b.Segs.Select(i => n + i)];
            }

            // the region's blocks, in their own frame's reading order, go where the region sits on the page: before the first
            // upright block that starts below its middle
            float mid = (core[1] + core[3]) / 2f;
            int at = blocks.FindIndex(b => b.Box[1] >= mid);
            if (at < 0) at = blocks.Count;
            blocks.InsertRange(at, sblocks);
            t["sideways_q"] = q;
            t["sideways_lines"] = side.Count;
            var outp = new Page { Width = page.Width, Height = page.Height, Segs = [.. segs, .. side], Blocks = blocks, Source = page.Source, Timings = t, Type = page.Type, TableEvidence = page.TableEvidence };
            outp.Html = Render.PageHtml(outp);
            return outp;
        }
        finally
        {
            t["sideways_ms"] = Ms(t0);
        }
    }
}
