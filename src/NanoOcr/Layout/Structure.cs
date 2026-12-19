using NanoOcr.Core;
using NanoOcr.Onnx;

namespace NanoOcr;

/// <summary>
/// Port of <c>structure.py: Structure</c>: WordGraph layout (blocks from clusters over same-block edges, labelled by
/// their words' summed class probabilities) and table structure (a table block's words through the table pass, cells
/// from same-cell clusters, rows and columns from same-row / same-column links, TabNet blended in with weight TAB_ENS).
/// <para>The released models all take the ruling-line inputs (51 word features, 18 edge features), which is what
/// Python reads from the session's input shapes; the multi-task WordGraph serves <c>wordgraph.onnx</c> and
/// <c>wordgraph_zh.onnx</c> through the <see cref="ModelProvider"/>.</para>
/// </summary>
public sealed class Structure
{
    public const double Keep = 0.7;
    public const int MaxWords = 2048;
    public const int TabBand = 384;
    public const double TabEns = 0.4;
    public const double SpanR = 0.6;
    public const double SpanC = 0.5;
    private static readonly int Pic = Array.IndexOf(WordGraph.Classes, "Picture");

    private readonly ModelProvider _models;
    private readonly IModelSession _sess;
    private readonly string _tabPath;
    private IModelSession? _tab;

    /// <param name="models">The model folder's provider.</param>
    /// <param name="onnxPath">wordgraph.onnx (or wordgraph_zh.onnx) in the model folder.</param>
    /// <param name="tabEns">A TableReader whose probabilities are blended into the table pass (null: WordGraph alone).</param>
    public Structure(ModelProvider models, string onnxPath, TableReader? tabEns = null)
    {
        _models = models;
        _sess = models.Open(onnxPath);
        string tp = Path.Combine(Path.GetDirectoryName(onnxPath) ?? "", "wordgraph_tab.onnx");
        _tabPath = models.ModelExists(tp) ? tp : "";
        TabEnsemble = tabEns;
    }

    /// <summary><c>uses_rules</c>: the model takes ruling lines (every released model does).</summary>
    public bool UsesRules => true;

    public TableReader? TabEnsemble { get; }

    private IModelSession TableSession() => _tab ??= _models.Open(_tabPath);

    /// <summary><c>_run</c>: (class probabilities [N, 12], table flags [N, 4], edge logits [N, K, 4], nb, nbm).</summary>
    private (float[] Cls, float[] Tab, float[] Edge, long[] Nb, bool[] Nbm) Run(IReadOnlyList<WgWord> words, double W, double H,
        (float[][], float[][])? rules = null, bool tablePass = false)
    {
        IModelSession sess = tablePass && _tabPath.Length > 0 ? TableSession() : _sess;
        WgInputs x = WordGraph.Prepare(words, W, H, UsesRules ? rules : null);
        int n = x.N, K = WordGraph.K;
        var mask = new bool[n];
        Array.Fill(mask, true);
        var feeds = new Dictionary<string, Tensor>
        {
            ["feats"] = Tensor.FromFloats(x.Feats, 1, n, WordGraph.NFeat),
            ["ids"] = Tensor.FromLongs(x.Ids, 1, n),
            ["nb"] = Tensor.FromLongs(x.Nb, 1, n, K),
            ["nbm"] = Tensor.FromBools(x.Nbm, 1, n, K),
            ["ef"] = Tensor.FromFloats(x.Ef, 1, n, K, WordGraph.NEdge),
            ["mask"] = Tensor.FromBools(mask, 1, n),
        };
        Tensor[] o = sess.Run(["cls", "tab", "edge"], feeds);
        int nc = WordGraph.Classes.Length;
        float[] cl = o[0].Floats[..(n * nc)].ToArray();
        float[] tb = o[1].Floats[..(n * 4)].ToArray();
        float[] el = o[2].Floats[..(n * K * 4)].ToArray();
        foreach (Tensor t in o) t.Release();
        Span<float> e = stackalloc float[nc];
        for (int i = 0; i < n; i++)
        {
            Span<float> row = cl.AsSpan(i * nc, nc);
            float mx = row[0];
            for (int c = 1; c < nc; c++) mx = MathF.Max(mx, row[c]);
            for (int c = 0; c < nc; c++) e[c] = MathF.Exp(row[c] - mx);
            float s = Pipeline.Py.PairwiseSum(e);
            for (int c = 0; c < nc; c++) row[c] = e[c] / s;
        }

        for (int i = 0; i < tb.Length; i++) tb[i] = Np.Sigmoid(tb[i]);
        return (cl, tb, el, x.Nb, x.Nbm);
    }

    // ------------------------------------------------------------------ layout

    /// <summary>
    /// <c>blocks</c>: layout blocks of a page's segments (each segment's own label goes to <see cref="Seg.Wg"/>).
    /// <paramref name="rules"/>: (hr, vr) ruling lines in page px (rules.find_rules).
    /// </summary>
    public List<Block> Blocks(IReadOnlyList<Seg> segs, int W, int H, (float[][] Hr, float[][] Vr)? rules = null)
    {
        var (words, wseg) = Words(segs);
        if (words.Count == 0) return [];
        int n = words.Count, nc = WordGraph.Classes.Length;
        var cls = new float[n * nc];
        var PA = new List<long>();
        var PB = new List<long>();
        var PV = new List<double>();
        foreach (List<int> g in Bands(words, MaxWords))
        {
            var (c, _, el, nb, nbm) = Run([.. g.Select(i => words[i])], W, H, rules);
            for (int k = 0; k < g.Count; k++) c.AsSpan(k * nc, nc).CopyTo(cls.AsSpan(g[k] * nc, nc));
            var (a, b, p) = WordGraph.EdgeProbsArr(nb, nbm, g.Count, el, 0);
            for (int q = 0; q < a.Length; q++)
            {
                PA.Add(g[(int)a[q]]);
                PB.Add(g[(int)b[q]]);
                PV.Add(p[q]);
            }
        }

        long[] ws = [.. wseg.Select(s => (long)s)];
        var (SA, SB, SS, SC) = WordGraph.AggregateArr([.. PA], [.. PB], [.. PV], ws);
        List<int> segsWithWords = [.. wseg.Distinct().Order()];
        var idx = new Dictionary<int, int>();
        for (int k = 0; k < segsWithWords.Count; k++) idx[segsWithWords[k]] = k;
        var edges = new List<(long, long, double, long)>(SA.Length);
        for (int q = 0; q < SA.Length; q++) edges.Add((idx[(int)SA[q]], idx[(int)SB[q]], SS[q], SC[q]));
        List<List<int>> groups = WordGraph.GraphClusters(segsWithWords.Count, edges);
        var segCls = new float[segs.Count * nc];
        for (int i = 0; i < n; i++)
            for (int c = 0; c < nc; c++) segCls[wseg[i] * nc + c] += cls[i * nc + c];
        var q0 = new float[nc];
        foreach (int s in segsWithWords)
        {
            segCls.AsSpan(s * nc, nc).CopyTo(q0);
            // not Python's: the normalised class probabilities, for the table-quality signals (no effect on the reading)
            float tot = 0;
            for (int c = 0; c < nc; c++) tot += q0[c];
            var wp = new float[nc];
            for (int c = 0; c < nc; c++) wp[c] = q0[c] / System.Math.Max(tot, 1e-9f);
            segs[s].WgProbs = wp;
            q0[Pic] = -1.0f;
            segs[s].Wg = WordGraph.ToLabel[WordGraph.Classes[Pipeline.Py.ArgMax(q0)]];
        }

        var o = new List<Block>();
        foreach (List<int> g in groups)
        {
            List<int> sids = InOrder(segs, [.. g.Select(k => segsWithWords[k])]);   // clusters come unordered
            var p = new float[nc];
            segCls.AsSpan(sids[0] * nc, nc).CopyTo(p);
            for (int q = 1; q < sids.Count; q++)
                for (int c = 0; c < nc; c++) p[c] += segCls[sids[q] * nc + c];
            p[Pic] = -1.0f;   // words alone don't make a picture: take the best other class
            string name = WordGraph.Classes[Pipeline.Py.ArgMax(p)];
            o.Add(new Block(WordGraph.ToLabel[name], sids, Box.Union(sids.Select(i => segs[i].Box))));
        }

        // segments without words (none in practice) become text blocks of their own
        for (int i = 0; i < segs.Count; i++)
            if (!idx.ContainsKey(i) && PyUnicode.Strip(segs[i].Text).Length > 0) o.Add(new Block("text", [i], Box.Copy(segs[i].Box)));
        return o;
    }

    // ------------------------------------------------------------------ tables

    /// <summary><c>table_html</c>: HTML of a table block's segments, or null when it has fewer than two words.</summary>
    public string? TableHtml(IReadOnlyList<Seg> segs) => TableHtml(segs, null);

    /// <summary>
    /// <see cref="TableHtml(IReadOnlyList{Seg})"/>, recording on <paramref name="evidence"/> (when given) how decided the
    /// table pass was: the mean ambiguity <c>1 - |2p - 1|</c> of its same-cell, same-row and same-column edges after the
    /// TabNet blend. Not Python's; the HTML is the same with or without it.
    /// </summary>
    public string? TableHtml(IReadOnlyList<Seg> segs, Tables.TableEvidence? evidence)
    {
        var (words, wseg) = Words(segs);
        if (words.Count < 2) return null;
        int n = words.Count;
        var b = new float[n * 4];
        for (int i = 0; i < n; i++)
            for (int c = 0; c < 4; c++) b[i * 4 + c] = (float)words[i].Box[c];
        double x0 = double.PositiveInfinity, y0 = double.PositiveInfinity, bx1 = double.NegativeInfinity, by1 = double.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            x0 = Math.Min(x0, b[i * 4]);
            y0 = Math.Min(y0, b[i * 4 + 1]);
            bx1 = Math.Max(bx1, b[i * 4 + 2]);
            by1 = Math.Max(by1, b[i * 4 + 3]);
        }

        foreach (WgWord w in words)
        {
            w.Box = [w.Box[0] - x0, w.Box[1] - y0, w.Box[2] - x0, w.Box[3] - y0];
            if (w.Loose is { } l) w.Loose = [l[0] - x0, l[1] - y0, l[2] - x0, l[3] - y0];
        }

        double W = Math.Max(bx1 - x0, 1.0), H = Math.Max(by1 - y0, 1.0);
        List<WgWord> mw = ModelWords(words);
        var tab = new float[n * 4];
        var HA = new List<long>[3];
        var HB = new List<long>[3];
        var HV = new List<double>[3];
        for (int h = 0; h < 3; h++)
        {
            HA[h] = [];
            HB[h] = [];
            HV[h] = [];
        }

        foreach (List<int> g in Bands(words, TabBand))
        {
            var (_, t, el, nb, nbm) = Run([.. g.Select(i => mw[i])], W, H, null, tablePass: true);
            for (int k = 0; k < g.Count; k++) t.AsSpan(k * 4, 4).CopyTo(tab.AsSpan(g[k] * 4, 4));
            for (int h = 0; h < 3; h++)
            {
                var (a, bb, p) = WordGraph.EdgeProbsArr(nb, nbm, g.Count, el, h + 1);
                for (int q = 0; q < a.Length; q++)
                {
                    HA[h].Add(g[(int)a[q]]);
                    HB[h].Add(g[(int)bb[q]]);
                    HV[h].Add(p[q]);
                }
            }
        }

        if (TabEnsemble is { } te)
        {
            // blend TabNet's probabilities in ((1 - e) * p + e * float(Pt), element by element)
            var (Pt, Nt) = te.Probs([.. mw.Select(w => new TabWord(w.Box[0], w.Box[1], w.Box[2], w.Box[3], w.Text))]);
            for (int k = 0; k < 3; k++)
                for (int q = 0; q < HV[k].Count; q++)
                    HV[k][q] = (1 - TabEns) * HV[k][q] + TabEns * (double)Pt[(k * n + HA[k][q]) * n + HB[k][q]];
            float a1 = (float)(1 - TabEns), a2 = (float)TabEns;
            for (int i = 0; i < tab.Length; i++) tab[i] = a1 * tab[i] + a2 * Nt[i];
        }

        if (evidence is not null)
        {
            evidence.CellAmbiguity = Ambiguity(HV[0]);
            evidence.RowAmbiguity = Ambiguity(HV[1]);
            evidence.ColumnAmbiguity = Ambiguity(HV[2]);
        }

        // cells: clusters over same-cell edges, from segment pieces
        int[] piece = Pieces(words, wseg);
        int npc = piece.Max() + 1;
        var members = new List<int>[npc];
        for (int k = 0; k < npc; k++) members[k] = [];
        for (int i = 0; i < n; i++) members[piece[i]].Add(i);
        var (ca, cbb, cs, cc) = WordGraph.AggregateArr([.. HA[0]], [.. HB[0]], [.. HV[0]], [.. piece.Select(v => (long)v)]);
        List<List<int>> cells = [.. WordGraph.GraphClusters(npc, Zip(ca, cbb, cs, cc), 0.5, members)
            .Where(c => c.Count > 0).Select(c => c.Order().ToList())];
        var cid = new long[n];
        for (int k = 0; k < cells.Count; k++)
            foreach (int i in cells[k]) cid[i] = k;
        int m = cells.Count;
        var cb = new float[m * 4];
        var flags = new float[m * 4];
        for (int k = 0; k < m; k++)
        {
            List<int> c = cells[k];
            cb[k * 4] = c.Min(i => b[i * 4]);
            cb[k * 4 + 1] = c.Min(i => b[i * 4 + 1]);
            cb[k * 4 + 2] = c.Max(i => b[i * 4 + 2]);
            cb[k * 4 + 3] = c.Max(i => b[i * 4 + 3]);
            TabNet.MeanRows(tab, c, flags.AsSpan(k * 4, 4));
        }

        var rowL = Zip(WordGraph.AggregateArr([.. HA[1]], [.. HB[1]], [.. HV[1]], cid));
        var colL = Zip(WordGraph.AggregateArr([.. HA[2]], [.. HB[2]], [.. HV[2]], cid));
        float[] cyc = [.. Enumerable.Range(0, m).Select(k => (cb[k * 4 + 1] + cb[k * 4 + 3]) / 2)];
        float[] cxc = [.. Enumerable.Range(0, m).Select(k => (cb[k * 4] + cb[k * 4 + 2]) / 2)];
        var (rows, nrow) = Axis(m, rowL, [.. Enumerable.Range(0, m).Select(k => flags[k * 4 + 2] > (float)SpanR)], cyc);
        var (cols, ncol) = Axis(m, colL, [.. Enumerable.Range(0, m).Select(k => flags[k * 4 + 3] > (float)SpanC)], cxc);
        cols = ResolveOverlaps(m, rows, cols, cb, 0);
        rows = ResolveOverlaps(m, cols, rows, cb, 1);
        var st = new TableStructure(
            [.. Enumerable.Range(0, m).Select(k => new TableCell(rows[k].Item1, rows[k].Item2, cols[k].Item1, cols[k].Item2, cells[k],
                flags[k * 4] > 0.5f, flags[k * 4 + 1] > 0.5f))], nrow, ncol);
        List<TabWord> tw = [.. words.Select(w => new TabWord(w.Box[0], w.Box[1], w.Box[2], w.Box[3], w.Text))];
        st = MergeComplementary(st, cb, [.. cells.Select(c => PyUnicode.Strip(TabNet.CellText(tw, c)).Length > 0)]);
        return TabNet.Html(tw, st);
    }

    private static double Ambiguity(List<double> p)
    {
        if (p.Count == 0) return 0;
        double a = 0;
        foreach (double v in p) a += 1 - System.Math.Abs(2 * v - 1);
        return a / p.Count;
    }

    private static List<(long, long, double, long)> Zip((long[] A, long[] B, double[] S, long[] C) t) => Zip(t.A, t.B, t.S, t.C);

    private static List<(long, long, double, long)> Zip(long[] a, long[] b, double[] s, long[] c)
    {
        var o = new List<(long, long, double, long)>(a.Length);
        for (int q = 0; q < a.Length; q++) o.Add((a[q], b[q], s[q], c[q]));
        return o;
    }

    /// <summary>
    /// <c>_merge_complementary</c>: adjacent columns that never show text of two different cells in one row, and whose
    /// x extents overlap or one of which is empty, are one column.
    /// </summary>
    internal static TableStructure MergeComplementary(TableStructure st, float[] cb, bool[] hasText)
    {
        var cells = st.Cells.Select(x => new[] { x.R0, x.R1, x.C0, x.C1 }).ToList();
        int ncol = st.NCol;

        Dictionary<int, int> Shows(int c)
        {
            var o = new Dictionary<int, int>();
            for (int k = 0; k < cells.Count; k++)
                if (hasText[k] && cells[k][2] <= c && c <= cells[k][3])
                    for (int r = cells[k][0]; r <= cells[k][1]; r++) o[r] = k;
            return o;
        }

        (double, double)? Extent(int c)
        {
            List<int> xs = [.. Enumerable.Range(0, cells.Count).Where(k => cells[k][2] == c && cells[k][3] == c && hasText[k])];
            return xs.Count > 0 ? (xs.Min(k => cb[k * 4]), xs.Max(k => cb[k * 4 + 2])) : null;
        }

        int col = 0;
        while (col < ncol - 1)
        {
            var a = Shows(col);
            var b = Shows(col + 1);
            bool clash = a.Any(kv => b.TryGetValue(kv.Key, out int v) && v != kv.Value);
            var bv = b.Values.ToHashSet();
            var av = a.Values.ToHashSet();
            int ownA = a.Count(kv => !bv.Contains(kv.Value));
            int ownB = b.Count(kv => !av.Contains(kv.Value));
            bool ok = !clash && (Math.Min(ownA, ownB) >= 1 || a.Count == 0 || b.Count == 0);
            if (ok && a.Count > 0 && b.Count > 0)
            {
                var ea = Extent(col);
                var eb = Extent(col + 1);
                ok = ea is null || eb is null || Math.Min(ea.Value.Item2, eb.Value.Item2) > Math.Max(ea.Value.Item1, eb.Value.Item1);
            }

            if (ok)
            {
                foreach (int[] x in cells)
                {
                    if (x[2] > col) x[2]--;
                    if (x[3] > col) x[3]--;
                }

                ncol--;
                continue;
            }

            col++;
        }

        return st with
        {
            Cells = [.. st.Cells.Select((x, k) => x with { R0 = cells[k][0], R1 = cells[k][1], C0 = cells[k][2], C1 = cells[k][3] })],
            NCol = ncol,
        };
    }

    /// <summary>
    /// <c>_resolve_overlaps</c>: cells sharing a row whose column ranges overlap: each contested column goes to the cell
    /// whose centre is nearer the column's centre (the median centre of its one-column cells). axis 0: columns within
    /// rows; 1: rows within columns.
    /// </summary>
    internal static Dictionary<int, (int, int)> ResolveOverlaps(int m, Dictionary<int, (int, int)> rows, Dictionary<int, (int, int)> cols,
        float[] cb, int axis)
    {
        int lo = axis == 0 ? 0 : 1, hi = axis == 0 ? 2 : 3;
        var ctr = new float[m];
        for (int k = 0; k < m; k++) ctr[k] = (cb[k * 4 + lo] + cb[k * 4 + hi]) / 2;
        var single = new Dictionary<int, List<double>>();
        for (int k = 0; k < m; k++)
        {
            if (cols[k].Item1 != cols[k].Item2) continue;
            if (!single.TryGetValue(cols[k].Item1, out var l)) single[cols[k].Item1] = l = [];
            l.Add(ctr[k]);
        }

        var cc = single.ToDictionary(kv => kv.Key, kv => Np.Median(kv.Value));
        var o = new Dictionary<int, (int, int)>(cols);
        for (int k = 0; k < m; k++)
        {
            for (int j = k + 1; j < m; j++)
            {
                if (rows[k].Item2 < rows[j].Item1 || rows[j].Item2 < rows[k].Item1) continue;   // not in a common row
                var (a0, a1) = o[k];
                var (b0, b1) = o[j];
                if (a1 < b0 || b1 < a0 || (a0 == a1 && b0 == b1)) continue;   // no overlap, or two one-column cells
                for (int c = Math.Max(a0, b0); c <= Math.Min(a1, b1); c++)
                {
                    if (!cc.TryGetValue(c, out double x)) continue;
                    float xf = (float)x;
                    int other = MathF.Abs(ctr[k] - xf) <= MathF.Abs(ctr[j] - xf) ? j : k;
                    var (o0, o1) = o[other];
                    if (o0 == o1) continue;   // never take a one-column cell's only column
                    if (c == o0) o[other] = (o0 + 1, o1);
                    else if (c == o1) o[other] = (o0, o1 - 1);
                }
            }
        }

        return o;
    }

    /// <summary><c>_in_order</c>: a block's segments in reading order: xy_cut over the segments (fewer than three: by
    /// line).</summary>
    internal static List<int> InOrder(IReadOnlyList<Seg> segs, List<int> ids)
    {
        if (ids.Count < 3) return Layout.SegsInOrder(segs, ids);
        double unit = Np.Median([.. ids.Select(i => (double)segs[i].Size)]);
        if (unit == 0) unit = 10.0;
        bool rtl = Layout.RtlText(ids.Select(i => segs[i].Text));
        List<int> order = Layout.XyCut([.. ids.Select(i => segs[i].Box)], unit, rtl);
        return [.. order.Select(k => ids[k])];
    }

    /// <summary><c>_model_words</c>: table-pass model inputs: each word with its loose (font ascent..descent) height.</summary>
    internal static List<WgWord> ModelWords(List<WgWord> words) =>
        [.. words.Select(w => w.Loose is { } l ? w.With([w.Box[0], l[1], w.Box[2], l[3]]) : w)];

    /// <summary><c>_words</c>: the segments' non-blank words as WordGraph input, and each word's segment index.</summary>
    internal static (List<WgWord> Words, List<int> WSeg) Words(IReadOnlyList<Seg> segs)
    {
        var words = new List<WgWord>();
        var wseg = new List<int>();
        for (int si = 0; si < segs.Count; si++)
        {
            Seg s = segs[si];
            List<float[]> lo = s.WLoose;
            var ws = new List<(float[] Box, string Text, float[]? Loose)>();
            for (int j = 0; j < s.Words.Count; j++)
                if (PyUnicode.Strip(s.Words[j].Text).Length > 0) ws.Add((s.Words[j].Box, s.Words[j].Text, j < lo.Count ? lo[j] : null));
            for (int k = 0; k < ws.Count; k++)
            {
                var (wb, wt, wl) = ws[k];
                words.Add(new WgWord
                {
                    Box = [wb[0], wb[1], wb[2], wb[3]], Text = wt, Size = s.Size, Bold = s.Bold, Q = s.Quarter, Ocr = s.Source == "ocr",
                    Line = s.Line, Seg = si, Pos = k, NSeg = ws.Count, Loose = wl is null ? null : [wl[0], wl[1], wl[2], wl[3]],
                });
                wseg.Add(si);
            }
        }

        return (words, wseg);
    }

    /// <summary><c>_bands</c>: word indices in groups of about <paramref name="band"/> words, cut between whole lines.</summary>
    internal static List<List<int>> Bands(List<WgWord> words, int band)
    {
        int n = words.Count;
        if (n <= band) return [[.. Enumerable.Range(0, n)]];
        var groups = new List<List<int>>();
        var cur = new List<int>();
        long? last = null;
        foreach (int i in Enumerable.Range(0, n).OrderBy(i => (words[i].Box[1] + words[i].Box[3]) / 2).ThenBy(i => words[i].Box[0]))
        {
            if (cur.Count >= band && words[i].Line != last)
            {
                groups.Add(cur);
                cur = [];
            }

            cur.Add(i);
            last = words[i].Line;
        }

        groups.Add(cur);
        return groups;
    }

    /// <summary><c>_pieces</c>: word -> piece id: a segment's words, cut at whitespace gaps of KEEP x height or more.</summary>
    internal static int[] Pieces(List<WgWord> words, List<int> wseg)
    {
        var o = new int[words.Count];
        var by = new SortedDictionary<int, List<int>>();
        for (int i = 0; i < wseg.Count; i++)
        {
            if (!by.TryGetValue(wseg[i], out var l)) by[wseg[i]] = l = [];
            l.Add(i);
        }

        int k = 0;
        foreach (var (_, l) in by)
        {
            List<int> ids = [.. l.OrderBy(i => words[i].Box[0])];
            double h = Math.Max(words[ids[0]].Box[3] - words[ids[0]].Box[1], 1.0);
            o[ids[0]] = k;
            for (int q = 0; q + 1 < ids.Count; q++)
            {
                if (words[ids[q + 1]].Box[0] - words[ids[q]].Box[2] >= Keep * h) k++;
                o[ids[q + 1]] = k;
            }

            k++;
        }

        return o;
    }

    /// <summary>
    /// <c>_axis</c>: rows (or columns) of m cells: clusters of the non-spanning cells over their links, ordered by centre;
    /// a spanning cell covers the clusters it links to. -> ({cell: (first, last)}, count).
    /// </summary>
    internal static (Dictionary<int, (int, int)> Pos, int Count) Axis(int m, List<(long A, long B, double S, long C)> links, bool[] span,
        float[] centre)
    {
        List<int> bse = [.. Enumerable.Range(0, m).Where(k => !span[k])];
        if (bse.Count == 0) bse = [.. Enumerable.Range(0, m)];
        var bi = new Dictionary<int, int>();
        for (int i = 0; i < bse.Count; i++) bi[bse[i]] = i;
        var sub = new List<(long, long, double, long)>();
        foreach (var (a, b, s, c) in links)
            if (bi.TryGetValue((int)a, out int x) && bi.TryGetValue((int)b, out int y)) sub.Add((x, y, s, c));
        List<List<int>> groups = [.. WordGraph.GraphClusters(bse.Count, sub).Select(g => g.Select(i => bse[i]).ToList())
            .OrderBy(g => FastNp.Median(g.Select(k => centre[k]).ToArray()))];
        var pos = new Dictionary<int, (int, int)>();
        var gid = new Dictionary<int, int>();
        for (int i = 0; i < groups.Count; i++)
            foreach (int k in groups[i])
            {
                pos[k] = (i, i);
                gid[k] = i;
            }

        float[] gc = [.. groups.Select(g => FastNp.Median(g.Select(k => centre[k]).ToArray()))];
        for (int k = 0; k < m; k++)
        {
            if (pos.ContainsKey(k)) continue;
            var acc = new List<(int G, double S, long C)>();
            foreach (var (a, b, s, c) in links)
            {
                if (a != k && b != k) continue;
                int o = (int)(a == k ? b : a);
                if (!gid.TryGetValue(o, out int g)) continue;
                int at = acc.FindIndex(e => e.G == g);
                if (at < 0) acc.Add((g, 0.0 + s, c));
                else acc[at] = (g, acc[at].S + s, acc[at].C + c);
            }

            List<int> rel = [.. acc.Where(e => e.S / e.C > 0.5).Select(e => e.G)];
            if (rel.Count == 0) rel = [gc.Length > 0 ? TabNet.ArgMinAbs(centre[k], gc) : 0];
            pos[k] = (rel.Min(), rel.Max());
        }

        return (pos, Math.Max(groups.Count, 1));
    }
}
