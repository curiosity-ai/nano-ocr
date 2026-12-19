using System.Diagnostics;
using NanoOcr.Core;
using NanoOcr.Imaging;
using NanoOcr.Pipeline;
using NanoOcr.Tables;

namespace NanoOcr;

/// <summary>A text layer's <see cref="Chars"/> as the math reader sees them (live: later edits to the layer show).</summary>
public sealed class LayerMathChars(Chars ch) : IMathChars
{
    public int Count => ch.Count;
    public string Text(int i) => ch.Text[i];
    public bool HasFonts => ch.Font.Count > 0;
    public string Font(int i) => ch.Font.Count > 0 ? ch.Font[i] ?? "" : "";
    public int Flags(int i) => ch.Flags.Length > 0 ? ch.Flags[i] : 0;
    public float Size(int i) => ch.Size[i];
    public ReadOnlySpan<float> Tight(int i) => ch.Tight[i].AsSpan(0, 4);
    public float OriginX(int i) => ch.Origin[i][0];
    public float OriginY(int i) => ch.Origin[i][1];
    public bool Generated(int i) => ch.Generated[i];
    public bool Invisible(int i) => ch.Invisible[i];
}

public sealed partial class Converter
{
    /// <summary><c>_finish</c>: blocks of one upright frame, stray Han dropped, then order and HTML.</summary>
    private Page Finish(GrayImage gray, List<Seg> segs, string source, Dictionary<string, double> t, RenderedPage? layer = null)
    {
        int H = gray.Height, W = gray.Width;
        bool stray = PipelineOps.StrayHanPage(segs);
        if (stray) segs = PipelineOps.DropStrayHan(segs);
        List<Block> blocks = Blocks(gray, segs, t, layer);
        PageTableEvidence? pte = _frameTables;
        if (stray || !segs.Any(sg => PipelineOps.HasHan(sg.Text)))
            foreach (Block bl in blocks)
                if (!string.IsNullOrEmpty(bl.Html) && PipelineOps.HasHan(bl.Html)) bl.Html = PipelineOps.RemoveHan(bl.Html);
        List<float[]> obst = layer is not null && layer.Turned == 0
            ? [.. layer.ImageBoxes.Select(b => new[] { (float)b[0], (float)b[1], (float)b[2], (float)b[3] })]
            : [];
        Page page = Assemble(W, H, segs, blocks, source, t, obst);
        page.TableEvidence = pte;
        return page;
    }

    /// <summary><c>_assemble</c>: reading order and HTML.</summary>
    private Page Assemble(int W, int H, List<Seg> segs, List<Block> blocks, string source, Dictionary<string, double> t,
        IReadOnlyList<float[]>? obstacles = null)
    {
        blocks = Layout.OrderBlocks(blocks, segs, W, H, Order, obstacles);
        var page = new Page { Width = W, Height = H, Segs = segs, Blocks = blocks, Source = source, Timings = t };
        page.Html = Render.PageHtml(page);
        return page;
    }

    /// <summary>
    /// <c>_blocks</c>: blocks of one upright frame: layout, label fixes, table structure, inline math (scans), math
    /// (text layer only). <paramref name="layer"/>: the frame's page on text pages, null on scans.
    /// </summary>
    private List<Block> Blocks(GrayImage gray, List<Seg> segs, Dictionary<string, double> t, RenderedPage? layer)
    {
        long t0 = Stopwatch.GetTimestamp();
        _frameRules = null;
        _frameTables = null;
        var hwv = new Dictionary<int, (string Text, List<Word> Words)>();
        int nOcr = segs.Count(sg => sg.Source == "ocr");
        int nAlt = segs.Count(sg => sg.Alt is not null);
        // layout and tables see L's readings where the handwriting reader replaced few lines (print pages)
        if (nAlt > 0 && nAlt <= PipelineOps.HwLayoutLMax * System.Math.Max(nOcr, 1))
        {
            for (int i = 0; i < segs.Count; i++)
            {
                Seg sg = segs[i];
                if (sg.Alt is not { } alt) continue;
                hwv[i] = (sg.Text, sg.Words);
                (sg.Text, sg.Words) = alt;
            }
        }

        bool cjk = segs.Any(sg => sg.WSpaced is not null);
        List<Block> blocks = LayoutBlocks(gray, segs, zh: cjk);
        if (nAlt > hwv.Count && nAlt > 0 && !cjk && hwv.Count == 0)
        {
            // a handwriting-heavy page keeps H's text for its layout, but its tables come from a pass on L's readings
            List<Seg> segL = [.. segs.Select(sg =>
            {
                if (sg.Alt is not { } alt) return sg;
                Seg c = sg.Clone();
                (c.Text, c.Words) = alt;
                return c;
            })];
            blocks = BlockRules.MergeTables(blocks, LayoutBlocks(gray, segL, zh: cjk), segs);
        }

        if (cjk && StructureZh is null)
            blocks = BlockRules.MergeTables(blocks, LayoutBlocks(gray, [.. segs.Select(PipelineOps.Spaced)]), segs);
        else if (cjk && StructureZhTab is not null)
            blocks = BlockRules.MergeTables(blocks, LayoutBlocks(gray, segs, st: StructureZhTab), segs);
        t["layout_ms"] = Ms(t0);
        BlockRules.Relabel(blocks, segs, layer?.Chars.Size, gray.Height);
        blocks = BlockRules.GlueTableHeads(blocks, segs);
        t0 = Stopwatch.GetTimestamp();
        if (blocks.Any(b => b.Label == "table")) blocks = GridGrow(blocks, segs, gray);
        TablesPass(blocks, segs);
        BlockRules.DemoteBulletTables(blocks);
        t["tables_ms"] = Ms(t0);
        if (hwv.Count > 0)
        {
            var inTab = blocks.Where(b => b.Label == "table").SelectMany(b => b.Segs).ToHashSet();
            foreach (var (i, (tx, ws)) in hwv)
                if (!inTab.Contains(i)) (segs[i].Text, segs[i].Words) = (tx, ws);
        }

        if (_inl is not null)
        {
            t0 = Stopwatch.GetTimestamp();
            InlineAfterLayout(gray, segs, blocks);
            t["inline_ms"] = Ms(t0);
        }

        if (Math is not null && layer is not null)
        {
            t0 = Stopwatch.GetTimestamp();
            LayerMath(blocks, segs, layer);
            t["math_ms"] = t.GetValueOrDefault("math_ms") + Ms(t0);
        }

        if (TableStructure is not null)
        {
            // not Python's (NanoOcrOptions.SlaNet): SLANet_plus's structure for the tables, filled with this frame's text
            t0 = Stopwatch.GetTimestamp();
            global::NanoOcr.Tables.SlaNetTables.Apply(TableStructure, gray, blocks, segs);
            t["slanet_ms"] = Ms(t0);
        }

        if (Options.TableQuality) _frameTables = TableSignals.Measure(gray.Width, gray.Height, segs, blocks, _frameRules);
        return blocks;
    }

    /// <summary>
    /// <c>_layout</c>: layout blocks: WordGraph (with the page's ruling lines), else the simple stand-in. An RTL page
    /// takes each block's label from a mirrored pass. <paramref name="zh"/>: the page's OCR words are Han / kana characters.
    /// </summary>
    private List<Block> LayoutBlocks(GrayImage gray, List<Seg> segs, bool zh = false, Structure? st = null)
    {
        int H = gray.Height, W = gray.Width;
        if (segs.Count > 0 && !_mirrored && PipelineOps.RtlLetters(segs) >= PipelineOps.RtlMirror)
        {
            List<Block> blocks, mb;
            _mirrored = true;
            try
            {
                blocks = LayoutBlocks(gray, segs, zh, st);
                mb = LayoutBlocks(PipelineOps.FlipH(gray), [.. segs.Select(sg => PipelineOps.MirrorSeg(sg, W))], zh, st);
            }
            finally
            {
                _mirrored = false;
            }

            var lab = new Dictionary<int, string>();
            foreach (Block b in mb) foreach (int i in b.Segs) lab[i] = b.Label;
            foreach (Block bl in blocks)
            {
                var votes = new List<(string L, int N)>();
                foreach (int i in bl.Segs)
                {
                    if (!lab.TryGetValue(i, out string? l)) continue;
                    int k = votes.FindIndex(v => v.L == l);
                    if (k < 0) votes.Add((l, 1));
                    else votes[k] = (l, votes[k].N + 1);
                }

                if (votes.Count > 0)
                {
                    var best = votes[0];
                    foreach (var v in votes) if (v.N > best.N) best = v;
                    bl.Label = best.L;
                }
            }

            return blocks;
        }

        st ??= zh && StructureZh is not null ? StructureZh : Structure;
        if (st is not null && segs.Count > 0)
        {
            (float[][], float[][])? rules = null;
            if (st.UsesRules && gray.Width * gray.Height > 1)
            {
                List<float[]> sb = [.. segs.Select(s => s.Box)];
                double unit = MedianHeight(segs);
                var (hr, vr) = Rules.FindRules(gray, unit, sb);
                rules = ([.. hr], [.. vr]);
                if (Options.TableQuality && !_mirrored && _frameRules is null) _frameRules = (rules.Value.Item1, rules.Value.Item2, unit);
            }

            return st.Blocks(segs, W, H, rules);
        }

        return Layout.BlocksSimple(segs, W, H);
    }

    /// <summary><c>float(_fmedian(sb[:, 3] - sb[:, 1]))</c> (float32).</summary>
    private static double MedianHeight(IReadOnlyList<Seg> segs)
    {
        var h = new float[segs.Count];
        for (int i = 0; i < h.Length; i++) h[i] = segs[i].Box[3] - segs[i].Box[1];
        return FastNp.Median(h);
    }

    private Func<IReadOnlyList<Seg>, string?>? TableRead =>
        Structure is not null ? Structure.TableHtml : Tables is not null ? Tables.Read : null;

    /// <summary>
    /// <c>_grid_grow</c>: each ruled grid holding (most of) a table block becomes one table block of every segment whose
    /// centre lies inside it; kept only when that reads as a >= 2-column table that is not a list.
    /// </summary>
    private List<Block> GridGrow(List<Block> blocks, List<Seg> segs, GrayImage gray)
    {
        var read = TableRead;
        if (read is null || segs.Count == 0) return blocks;
        float[][] sb = [.. segs.Select(s => s.Box)];
        double unit = MedianHeight(segs);
        var (hrL, vrL) = Rules.FindRules(gray, unit, sb);
        float[][] hr = [.. hrL], vr = [.. vrL];
        var cx = new float[sb.Length];
        var cy = new float[sb.Length];
        for (int i = 0; i < sb.Length; i++)
        {
            cx[i] = (sb[i][0] + sb[i][2]) / 2;
            cy[i] = (sb[i][1] + sb[i][3]) / 2;
        }

        bool Good(string? h) => h is not null && h.Length > 0 && BlockRules.TableColumns(h) >= 2 && !BlockRules.ListTable(h);
        foreach (var (gx0, gy0, gx1, gy1) in BlockRules.GridRegions(hr, vr, unit))
        {
            double Share(float[] b)
            {
                double ix = System.Math.Max(0.0, System.Math.Min(gx1, b[2]) - System.Math.Max(gx0, b[0]));
                double iy = System.Math.Max(0.0, System.Math.Min(gy1, b[3]) - System.Math.Max(gy0, b[1]));
                return ix * iy / System.Math.Max(1.0, (double)((b[2] - b[0]) * (b[3] - b[1])));
            }

            List<Block> mem = [.. blocks.Where(bl => bl.Label == "table" && Share(bl.Box) > 0.5)];
            if (mem.Count == 0) continue;
            if (mem.Any(bl => Good(read([.. bl.Segs.Select(i => PipelineOps.Spaced(segs[i]))])))) continue;
            double gw = gx1 - gx0, gh = gy1 - gy0;
            int nvl = vr.Count(r => (float)(gx0 - 2) <= (r[0] + r[2]) / 2 && (r[0] + r[2]) / 2 <= (float)(gx1 + 2)
                                    && Overlap(gy1, r[3], gy0, r[1]) >= 0.5 * gh);
            int nhl = hr.Count(r => (float)(gy0 - 2) <= (r[1] + r[3]) / 2 && (r[1] + r[3]) / 2 <= (float)(gy1 + 2)
                                    && Overlap(gx1, r[2], gx0, r[0]) >= 0.5 * gw);
            if (nvl < 3 || nhl < 3) continue;
            double tol = 0.3 * unit;
            float lx = (float)(gx0 - tol), hx = (float)(gx1 + tol), ly = (float)(gy0 - tol), hy = (float)(gy1 + tol);
            List<int> inside = [.. Enumerable.Range(0, segs.Count).Where(i => lx <= cx[i] && cx[i] <= hx && ly <= cy[i] && cy[i] <= hy)];
            var ins = inside.ToHashSet();
            if (inside.Count == 0 || blocks.Any(bl => bl.Label == "table" && ins.IsSubsetOf(bl.Segs))) continue;
            string? h = read([.. inside.Select(i => PipelineOps.Spaced(segs[i]))]);
            if (!Good(h)) continue;
            var nb = new Block("table", inside, [(float)gx0, (float)gy0, (float)gx1, (float)gy1]);
            var out_ = new List<Block>();
            bool placed = false;
            foreach (Block bl in blocks)
            {
                if (!placed && bl.Segs.Any(ins.Contains))
                {
                    out_.Add(nb);
                    placed = true;
                }

                List<int> rest = [.. bl.Segs.Where(i => !ins.Contains(i))];
                if (rest.Count == bl.Segs.Count) out_.Add(bl);
                else if (rest.Count > 0)
                    out_.Add(new Block(bl.Label, rest, [rest.Min(i => sb[i][0]), rest.Min(i => sb[i][1]), rest.Max(i => sb[i][2]), rest.Max(i => sb[i][3])], bl.Html));
            }

            blocks = out_;
        }

        return blocks;
    }

    /// <summary><c>min(a1, b1) - max(a0, b0)</c> with a Python float and a float32 rule coordinate (NEP 50: a float32
    /// operand makes the subtraction float32).</summary>
    private static double Overlap(double a1, float b1, double a0, float b0)
    {
        bool f1 = b1 < a1, f0 = b0 > a0;   // which operand min / max returned (the first on a tie)
        if (!f1 && !f0) return a1 - a0;
        float x = f1 ? b1 : (float)a1, y = f0 ? b0 : (float)a0;
        return x - y;
    }

    /// <summary>
    /// <c>_tables</c>: each table block's HTML. A table block whose structure cannot be read, that comes out as a single
    /// column, or whose rows are each one detected line, becomes text (a list when it reads as one).
    /// </summary>
    private void TablesPass(List<Block> blocks, List<Seg> segs)
    {
        var read = TableRead;
        if (read is null) return;
        foreach (Block bl in blocks)
        {
            if (bl.Label != "table") continue;
            List<Seg> sp = [.. bl.Segs.Select(i => PipelineOps.Spaced(segs[i]))];
            TableEvidence? ev = Options.TableQuality ? new TableEvidence() : null;
            string? h = ev is not null && Structure is not null ? Structure.TableHtml(sp, ev) : read(sp);
            if (ev is not null)
            {
                ev.NanoOcr = TableShapeInfo.Of(h);
                bl.TableEvidence = ev;
            }

            if (!string.IsNullOrEmpty(h) && BlockRules.TableColumns(h) >= 2 && BlockRules.OneLineRows(segs, bl.Segs)) h = null;
            if (!string.IsNullOrEmpty(h) && BlockRules.TableColumns(h) >= 2 && !BlockRules.ListTable(h)) bl.Html = h;
            else bl.Label = !string.IsNullOrEmpty(h) && BlockRules.ListTable(h) ? "list" : "text";
        }
    }

    /// <summary><c>_math</c>: formulas from the text layer, written into the blocks' segments as LaTeX.</summary>
    private void LayerMath(List<Block> blocks, List<Seg> segs, RenderedPage layer)
    {
        Chars ch = layer.Chars;
        var mc = new LayerMathChars(ch);
        float[] rules = [.. layer.Rules.SelectMany(r => r.Take(4))];
        foreach (Block bl in blocks)
        {
            if (bl.Label is "table" or "figure") continue;
            List<int> ids = [.. bl.Segs.SelectMany(si => segs[si].Chars.SelectMany(wc => wc))];
            if (ids.Count == 0) continue;
            if (ids.Count > PipelineOps.MathWin)
            {
                List<List<int>> sl = [.. bl.Segs.Select(si => segs[si].Chars.SelectMany(wc => wc).ToList())];
                bool[] hit = [.. sl.Select(li => li.Any(c => MathRead.LooksMath(ch.Text[c], ch.Font.Count > 0 ? ch.Font[c] : "", _pageMathy)))];
                ids = [];
                for (int j = 0; j < sl.Count; j++)
                {
                    bool keep = false;
                    for (int q = System.Math.Max(0, j - 1); q < System.Math.Min(sl.Count, j + 2); q++) keep |= hit[q];
                    if (keep) ids.AddRange(sl[j]);
                }

                if (ids.Count == 0) continue;
            }

            var (forms, _) = Math!.Read(mc, ids, rules, bl.Box, false, _pageMathy);
            if (forms.Count > 0 && bl.Label != "equation") forms = [.. forms.Where(f => !MathRules.ProseForm(f, mc, _pageMathy))];
            if (forms.Count > 0) MathRules.ApplyMath(segs, bl, forms, mc, bl.Label == "equation");
        }
    }
}
