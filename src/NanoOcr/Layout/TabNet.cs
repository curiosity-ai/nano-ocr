using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;

namespace NanoOcr;

/// <summary>A table word (Python: <c>[x0, y0, x1, y1, text]</c>, Python floats).</summary>
public sealed record TabWord(double X0, double Y0, double X1, double Y1, string Text)
{
    public double this[int i] => i switch { 0 => X0, 1 => Y0, 2 => X1, 3 => Y1, _ => throw new IndexOutOfRangeException() };
}

/// <summary>One cell of a decoded table: rows r0..r1, columns c0..c1, its words, header / projected-row-header flags.</summary>
public sealed record TableCell(int R0, int R1, int C0, int C1, List<int> Words, bool Head, bool Prh);

/// <summary>A decoded table (Python: <c>{"cells": [...], "nrow", "ncol"}</c>).</summary>
public sealed record TableStructure(List<TableCell> Cells, int NRow, int NCol);

/// <summary>
/// Port of <c>tabnet.py</c>: TabNet's features (per word, per word pair), its decoding into cells, rows and columns, and
/// the table's HTML. The torch network and the training labels are not ported.
/// </summary>
public static partial class TabNet
{
    public const int ShapeBuckets = 512;
    public const int NFeat = 18;
    public const int NPair = 10;
    public static readonly string[] NodeHeads = ["head", "prh", "rspan", "cspan"];

    /// <summary>The merge thresholds: same cell, same row, same column.</summary>
    public static readonly double[] Thr = [0.5, 0.5, 0.5];

    /// <summary>
    /// <c>shape</c>: A-Z -> X, a-z -> x, 0-9 -> d, any other non-ASCII code point -> u, runs of one character cut to two
    /// (<c>(.)\1+</c>: not newlines), first 10 characters.
    /// </summary>
    public static string Shape(string t)
    {
        var sb = new StringBuilder(t.Length);
        foreach (Rune r in t.EnumerateRunes())
        {
            int c = r.Value;
            char m = c is >= 'A' and <= 'Z' ? 'X' : c is >= 'a' and <= 'z' ? 'x' : c is >= '0' and <= '9' ? 'd' : c > 0x7f ? 'u' : (char)c;
            if (m != '\n' && sb.Length >= 2 && sb[^1] == m && sb[^2] == m) continue;
            sb.Append(m);
        }

        return sb.Length > 10 ? sb.ToString(0, 10) : sb.ToString();
    }

    /// <summary><c>shape_id</c>.</summary>
    public static long ShapeId(string t) => Np.Crc32(Encoding.UTF8.GetBytes(Shape(t))) % ShapeBuckets;

    private static readonly HashSet<string> Dash = ["–", "-", "—", "−", "NA", "n/a", "N/A", "ND", "nd", "…", "..."];

    [GeneratedRegex(@"^[\(\[]?[-+−–<>≤≥~±]?\$?\d[\d,.\s]*%?[\)\]]?[*†‡a-z]?$", RegexOptions.CultureInvariant)]
    private static partial Regex NumRe();

    /// <summary><c>_text_feats</c>.</summary>
    public static double[] TextFeats(string t)
    {
        int[] cps = Pipeline.Py.CodePoints(t);
        double n = Math.Max(cps.Length, 1);
        int dig = 0, alpha = 0, upper = 0, non = 0;
        foreach (int c in cps)
        {
            if (PyUnicode.IsDigit(c)) dig++;
            if (PyUnicode.IsAlpha(c)) alpha++;
            if (PyUnicode.IsUpper(c)) upper++;
            if (!PyUnicode.IsAlnum(c)) non++;
        }

        return
        [
            Math.Min(cps.Length, 30) / 10.0, dig / n, alpha / n, upper / n, non / n, NumRe().IsMatch(t) ? 1 : 0,
            cps.Length > 0 && PyUnicode.IsUpper(cps[0]) ? 1 : 0, t.EndsWith(':') ? 1 : 0,
            t.Contains('%') || t.Contains('(') ? 1 : 0, Dash.Contains(t) ? 1 : 0,
        ];
    }

    /// <summary><c>features</c>: (feats [N, N_FEAT], shape ids [N], boxes in median-height units [N, 4]).</summary>
    public static (float[] Feats, long[] Ids, float[] U) Features(IReadOnlyList<TabWord> words)
    {
        int n = words.Count;
        var b = new float[n * 4];
        for (int i = 0; i < n; i++)
            for (int c = 0; c < 4; c++) b[i * 4 + c] = (float)words[i][c];
        float x0 = float.PositiveInfinity, y0 = float.PositiveInfinity, x1 = float.NegativeInfinity, y1 = float.NegativeInfinity;
        var hs = new float[n];
        for (int i = 0; i < n; i++)
        {
            x0 = MathF.Min(x0, b[i * 4]);
            y0 = MathF.Min(y0, b[i * 4 + 1]);
            x1 = MathF.Max(x1, b[i * 4 + 2]);
            y1 = MathF.Max(y1, b[i * 4 + 3]);
            hs[i] = b[i * 4 + 3] - b[i * 4 + 1];
        }

        double W = Math.Max((double)(x1 - x0), 1.0), H = Math.Max((double)(y1 - y0), 1.0);
        double h = Math.Max((double)FastNp.Median(hs), 1.0);
        float hf = (float)h, Wf = (float)W, Hf = (float)H;
        var u = new float[n * 4];
        var f = new float[n * NFeat];
        for (int i = 0; i < n; i++)
        {
            u[i * 4] = (b[i * 4] - x0) / hf;
            u[i * 4 + 1] = (b[i * 4 + 1] - y0) / hf;
            u[i * 4 + 2] = (b[i * 4 + 2] - x0) / hf;
            u[i * 4 + 3] = (b[i * 4 + 3] - y0) / hf;
            Span<float> r = f.AsSpan(i * NFeat, NFeat);
            r[0] = (b[i * 4] - x0) / Wf;
            r[1] = (b[i * 4 + 1] - y0) / Hf;
            r[2] = (b[i * 4 + 2] - x0) / Wf;
            r[3] = (b[i * 4 + 3] - y0) / Hf;
            r[4] = (b[i * 4 + 2] - b[i * 4]) / hf / 10;
            r[5] = (b[i * 4 + 3] - b[i * 4 + 1]) / hf;
            r[6] = (float)(W / h / 100);
            r[7] = (float)(H / h / 100);
            double[] tf = TextFeats(words[i].Text);
            for (int k = 0; k < 10; k++) r[8 + k] = (float)tf[k];
        }

        long[] ids = [.. words.Select(w => ShapeId(w.Text))];
        return (f, ids, u);
    }

    /// <summary><c>_lines</c>: text line id per word (words chained by vertical overlap of half the smaller height).</summary>
    public static long[] Lines(float[] u, int n)
    {
        var line = new long[n];
        if (n == 0) return line;
        int[] order = [.. Enumerable.Range(0, n).OrderBy(i => (u[i * 4 + 1] + u[i * 4 + 3]) / 2)];
        long k = 0;
        float lo = u[order[0] * 4 + 1], hi = u[order[0] * 4 + 3];
        foreach (int i in order.Skip(1))
        {
            float ov = MathF.Min(hi, u[i * 4 + 3]) - MathF.Max(lo, u[i * 4 + 1]);
            if (ov > 0.5f * MathF.Min(hi - lo, u[i * 4 + 3] - u[i * 4 + 1]))
            {
                lo = MathF.Min(lo, u[i * 4 + 1]);
                hi = MathF.Max(hi, u[i * 4 + 3]);
            }
            else
            {
                k++;
                lo = u[i * 4 + 1];
                hi = u[i * 4 + 3];
            }

            line[i] = k;
        }

        return line;
    }

    /// <summary><c>pair_features</c>: [N, N, N_PAIR] from boxes in median-height units.</summary>
    public static float[] PairFeatures(float[] u, int n)
    {
        var p = new float[n * n * NPair];
        long[] line = Lines(u, n);
        var gapmax = new float[n * n];
        Array.Fill(gapmax, -1f);
        foreach (var grp in Enumerable.Range(0, n).GroupBy(i => line[i]))
        {
            int[] ids = [.. grp.OrderBy(i => u[i * 4])];
            int m = ids.Length;
            if (m < 2) continue;
            var g = new float[m - 1];
            float right = u[ids[0] * 4 + 2];
            for (int k = 0; k < m - 1; k++)
            {
                if (k > 0) right = MathF.Max(right, u[ids[k] * 4 + 2]);
                g[k] = MathF.Max(u[ids[k + 1] * 4] - right, 0);
            }

            for (int a = 0; a < m; a++)
            {
                gapmax[ids[a] * n + ids[a]] = 0f;
                float acc = float.NegativeInfinity;
                for (int c = a + 1; c < m; c++)
                {
                    acc = MathF.Max(acc, g[c - 1]);
                    gapmax[ids[a] * n + ids[c]] = acc;
                    gapmax[ids[c] * n + ids[a]] = acc;
                }
            }
        }

        for (int i = 0; i < n; i++)
        {
            float ui0 = u[i * 4], ui1 = u[i * 4 + 1], ui2 = u[i * 4 + 2], ui3 = u[i * 4 + 3];
            float cxi = (ui0 + ui2) / 2, cyi = (ui1 + ui3) / 2;
            for (int j = 0; j < n; j++)
            {
                float uj0 = u[j * 4], uj1 = u[j * 4 + 1], uj2 = u[j * 4 + 2], uj3 = u[j * 4 + 3];
                float cxj = (uj0 + uj2) / 2, cyj = (uj1 + uj3) / 2;
                float ox = MathF.Min(ui2, uj2) - MathF.Max(ui0, uj0);
                float oy = MathF.Min(ui3, uj3) - MathF.Max(ui1, uj1);
                float wmin = MathF.Max(MathF.Min(ui2 - ui0, uj2 - uj0), 0.3f);
                float hmin = MathF.Max(MathF.Min(ui3 - ui1, uj3 - uj1), 0.3f);
                Span<float> r = p.AsSpan((i * n + j) * NPair, NPair);
                r[0] = Np.SignedLog(cxj - cxi);
                r[1] = Np.SignedLog(cyj - cyi);
                r[2] = Math.Clamp(ox / wmin, -3f, 1f);
                r[3] = Math.Clamp(oy / hmin, -3f, 1f);
                r[4] = Np.SignedLog(uj0 - ui0);
                r[5] = Np.SignedLog(uj2 - ui2);
                r[6] = Np.SignedLog(-ox);
                r[7] = Np.SignedLog(-oy);
                r[8] = line[i] == line[j] ? 1f : 0f;
                float gm = gapmax[i * n + j];
                r[9] = gm >= 0 ? Np.Log1p(MathF.Max(gm, 0)) : -1f;
            }
        }

        return p;
    }

    // ------------------------------------------------------------------ decoding

    /// <summary>
    /// <c>_clusters</c>: average-link agglomerative clustering on a probability matrix [n, n]: merge the pair of clusters
    /// with the highest mean probability (the first in row-major order on ties) while it is above thr.
    /// </summary>
    public static List<List<int>> Clusters(double[,] p, double thr = 0.5)
    {
        int n = p.GetLength(0);
        var groups = new List<int>[n];
        for (int i = 0; i < n; i++) groups[i] = [i];
        if (n < 2) return [.. groups];
        var sums = (double[,])p.Clone();
        for (int i = 0; i < n; i++) sums[i, i] = -1;
        var size = new double[n];
        Array.Fill(size, 1.0);
        var alive = new bool[n];
        Array.Fill(alive, true);
        var avg = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) avg[i, j] = i == j ? -1 : sums[i, j] / (size[i] * size[j]);
        var bc = new int[n];
        var bv = new double[n];
        for (int r = 0; r < n; r++) (bc[r], bv[r]) = RowArgMax(avg, r, n);
        var row = new double[n];
        var col = new double[n];
        while (true)
        {
            int i = ArgMax(bv);
            int j = bc[i];
            if (!(bv[i] > thr)) break;
            groups[i].AddRange(groups[j]);
            groups[j] = [];
            for (int c = 0; c < n; c++) sums[i, c] += sums[j, c];
            for (int r = 0; r < n; r++) sums[r, i] += sums[r, j];
            sums[i, i] = -1;
            size[i] += size[j];
            alive[j] = false;
            for (int c = 0; c < n; c++)
            {
                row[c] = sums[i, c] / (size[i] * size[c]);
                if (!alive[c]) row[c] = -1;
                col[c] = sums[c, i] / (size[c] * size[i]);
                if (!alive[c]) col[c] = -1;
            }

            row[i] = -1;
            col[i] = -1;
            for (int c = 0; c < n; c++) avg[i, c] = row[c];
            for (int r = 0; r < n; r++) avg[r, i] = col[r];
            for (int c = 0; c < n; c++) avg[j, c] = -1;
            for (int r = 0; r < n; r++) avg[r, j] = -1;
            bv[j] = double.NegativeInfinity;
            var redo = new HashSet<int> { i };
            for (int r = 0; r < n; r++)
            {
                if (!alive[r]) continue;
                if (bc[r] == i || bc[r] == j)
                {
                    redo.Add(r);
                }
                else if (col[r] > bv[r] || (col[r] == bv[r] && i < bc[r]))
                {
                    bc[r] = i;
                    bv[r] = col[r];
                }
            }

            foreach (int r in redo) (bc[r], bv[r]) = RowArgMax(avg, r, n);
        }

        return [.. groups.Where(g => g.Count > 0)];
    }

    private static (int, double) RowArgMax(double[,] a, int r, int n)
    {
        int best = 0;
        for (int c = 1; c < n; c++)
            if (a[r, c] > a[r, best]) best = c;
        return (best, a[r, best]);
    }

    private static int ArgMax(double[] a)
    {
        int best = 0;
        for (int c = 1; c < a.Length; c++)
            if (a[c] > a[best]) best = c;
        return best;
    }

    /// <summary>
    /// <c>decode</c>: pair [3, N, N] and node [N, 4] probabilities -> cells (r0, r1, c0, c1, word ids, head, prh), nrow, ncol.
    /// <paramref name="cells"/>: the word groups to use as cells (default: clusters of pair[0]).
    /// </summary>
    public static TableStructure Decode(IReadOnlyList<TabWord> words, float[] pair, float[] node, List<List<int>>? cells = null)
    {
        int n = words.Count;
        if (cells is null)
        {
            var p0 = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) p0[i, j] = pair[i * n + j];
            cells = Clusters(p0, Thr[0]);
        }

        int m = cells.Count;
        var cb = new float[m * 4];
        for (int k = 0; k < m; k++)
        {
            float a0 = float.PositiveInfinity, a1 = float.PositiveInfinity, a2 = float.NegativeInfinity, a3 = float.NegativeInfinity;
            foreach (int w in cells[k])
            {
                a0 = MathF.Min(a0, (float)words[w].X0);
                a1 = MathF.Min(a1, (float)words[w].Y0);
                a2 = MathF.Max(a2, (float)words[w].X1);
                a3 = MathF.Max(a3, (float)words[w].Y1);
            }

            (cb[k * 4], cb[k * 4 + 1], cb[k * 4 + 2], cb[k * 4 + 3]) = (a0, a1, a2, a3);
        }

        double[,] CellP(int head)
        {
            var o = new double[m, m];
            for (int a = 0; a < m; a++)
            {
                for (int c = a + 1; c < m; c++)
                {
                    var v = new float[cells[a].Count * cells[c].Count];
                    int q = 0;
                    foreach (int x in cells[a])
                        foreach (int y in cells[c]) v[q++] = pair[(head * n + x) * n + y];
                    o[a, c] = o[c, a] = Pipeline.Py.Mean(v);
                }
            }

            return o;
        }

        double[,] prow = CellP(1), pcol = CellP(2);
        var nd = new float[m * 4];
        for (int k = 0; k < m; k++) MeanRows(node, cells[k], nd.AsSpan(k * 4, 4));
        var rspan = new bool[m];
        var cspan = new bool[m];
        for (int k = 0; k < m; k++)
        {
            rspan[k] = nd[k * 4 + 2] > 0.5f;
            cspan[k] = nd[k * 4 + 3] > 0.5f;
        }

        (Dictionary<int, (int, int)>, int) Axis(double[,] pp, bool[] span, int lo, int hi, double thr)
        {
            List<int> bse = [.. Enumerable.Range(0, m).Where(k => !span[k])];
            if (bse.Count == 0) bse = [.. Enumerable.Range(0, m)];
            var sub = new double[bse.Count, bse.Count];
            for (int a = 0; a < bse.Count; a++)
                for (int c = 0; c < bse.Count; c++) sub[a, c] = pp[bse[a], bse[c]];
            float Mid(int k) => (cb[k * 4 + lo] + cb[k * 4 + hi]) / 2;
            List<List<int>> groups = [.. Clusters(sub, thr).Select(g => g.Select(i => bse[i]).ToList())
                .OrderBy(g => FastNp.Median(g.Select(Mid).ToArray()))];
            var pos = new Dictionary<int, (int, int)>();
            for (int i = 0; i < groups.Count; i++)
                foreach (int k in groups[i]) pos[k] = (i, i);
            float[] centre = [.. groups.Select(g => FastNp.Median(g.Select(Mid).ToArray()))];
            for (int k = 0; k < m; k++)
            {
                if (pos.ContainsKey(k)) continue;
                var rel = new List<int>();
                for (int i = 0; i < groups.Count; i++)
                {
                    double[] v = [.. groups[i].Select(g => pp[k, g])];
                    if (Pipeline.PyDouble.Mean(v) > 0.5) rel.Add(i);
                }

                if (rel.Count == 0)
                {
                    float c = Mid(k);
                    rel.Add(ArgMinAbs(c, centre));
                }

                pos[k] = (rel.Min(), rel.Max());
            }

            return (pos, groups.Count);
        }

        var (rows, nrow) = Axis(prow, rspan, 1, 3, Thr[1]);
        var (cols, ncol) = Axis(pcol, cspan, 0, 2, Thr[2]);
        var outp = new List<TableCell>(m);
        for (int k = 0; k < m; k++)
        {
            var (r0, r1) = rows[k];
            var (c0, c1) = cols[k];
            outp.Add(new TableCell(r0, r1, c0, c1, cells[k], nd[k * 4] > 0.5f, nd[k * 4 + 1] > 0.5f));
        }

        return new TableStructure(outp, nrow, ncol);
    }

    /// <summary><c>np.argmin([abs(c - x) for x in centre])</c> with c float32 and x Python floats (float32 arithmetic).</summary>
    internal static int ArgMinAbs(float c, IReadOnlyList<float> centre)
    {
        int best = 0;
        for (int i = 1; i < centre.Count; i++)
            if (MathF.Abs(c - centre[i]) < MathF.Abs(c - centre[best])) best = i;
        return best;
    }

    /// <summary><c>a[rows].mean(0)</c> of a float32 [N, 4] array: rows summed in order, divided in float32.</summary>
    internal static void MeanRows(float[] a, IReadOnlyList<int> rows, Span<float> dst)
    {
        for (int c = 0; c < 4; c++)
        {
            float s = a[rows[0] * 4 + c];
            for (int q = 1; q < rows.Count; q++) s += a[rows[q] * 4 + c];
            dst[c] = s / rows.Count;
        }
    }

    // ------------------------------------------------------------------ text and HTML

    /// <summary>
    /// <c>_cell_lines</c>: a cell's lines with words hyphenated at a line break rejoined (render.hyphen_join decides keep
    /// / drop, a lower-case continuation with no evidence drops the hyphen).
    /// </summary>
    public static List<string> CellLines(IEnumerable<string> lines)
    {
        var o = new List<string>();
        foreach (string t in lines)
        {
            if (o.Count > 0 && o[^1].EndsWith('-') && Np.Len(o[^1]) > 1 && PyUnicode.IsAlpha(Np.CpFromEnd(o[^1], 2))
                && t.Length > 0 && PyUnicode.IsLower(Np.Prefix(t, 1)) && Render.MatchFirst(t) is not null)
            {
                string? d = Render.HyphenJoin(o[^1], t);
                o[^1] = d == "keep" ? o[^1] + t : o[^1][..^1] + t;
            }
            else
            {
                o.Add(t);
            }
        }

        return o;
    }

    /// <summary>
    /// <c>cell_text</c>: a cell's words in reading order: lines top to bottom (joined with sep), words left to right
    /// (right to left on a Hebrew / Arabic line).
    /// </summary>
    public static string CellText(IReadOnlyList<TabWord> words, IReadOnlyList<int> ids, string sep = " ")
    {
        List<int> ws = [.. ids.OrderBy(i => (words[i].Y0 + words[i].Y1) / 2).ThenBy(i => words[i].X0)];
        var lines = new List<List<int>>();
        List<double> al = [.. ws.Where(i => Np.Cps(words[i].Text).Any(PyUnicode.IsAlnum)).Select(i => words[i].Y1 - words[i].Y0)];
        double hm = al.Count > 0 ? Np.Median(al) : 0.0;
        foreach (int i in ws)
        {
            double h = Math.Max(words[i].Y1 - words[i].Y0, hm);
            double cy = (words[i].Y0 + words[i].Y1) / 2;
            if (lines.Count > 0 && Math.Abs(cy - Np.Mean([.. lines[^1].Select(j => (words[j].Y0 + words[j].Y1) / 2)])) < 0.5 * h)
                lines[^1].Add(i);
            else
                lines.Add([i]);
        }

        var o = new List<string>();
        foreach (var l in lines)
        {
            string t = string.Join(" ", l.Select(i => words[i].Text));
            bool rtl = TextLines.RtlShare(t) > 0.5;
            o.Add(string.Join(" ", (rtl ? l.OrderBy(i => -words[i].X1) : l.OrderBy(i => words[i].X0)).Select(i => words[i].Text)));
        }

        return string.Join(sep, o);
    }

    /// <summary>
    /// <c>html</c>: the table as HTML: a grid of nrow x ncol slots, each cell at its top-left slot with its spans; the
    /// header rows (from the top, while most of a row's cells are header) as th; each printed line of a cell on a line of
    /// its own (br). <paramref name="st"/> is left as it is.
    /// </summary>
    public static string Html(IReadOnlyList<TabWord> words, TableStructure st)
    {
        int nrow = st.NRow, ncol = st.NCol;
        var cells = new List<TableCell>(st.Cells);
        var grid = new int?[nrow, ncol];
        var cover = new Dictionary<(int, int), int>();
        for (int k = 0; k < cells.Count; k++)
        {
            var (r0, r1, c0, c1) = (cells[k].R0, cells[k].R1, cells[k].C0, cells[k].C1);
            if (grid[r0, c0] is null)
            {
                grid[r0, c0] = k;
                for (int r = r0; r <= r1; r++)
                    for (int c = c0; c <= c1; c++)
                        if ((r, c) != (r0, c0) && grid[r, c] is null)
                        {
                            grid[r, c] = -1;
                            cover[(r, c)] = k;
                        }
            }
            else
            {
                int j = grid[r0, c0]!.Value >= 0 ? grid[r0, c0]!.Value : cover[(r0, c0)];
                cells[j] = cells[j] with { Words = [.. cells[j].Words, .. cells[k].Words] };
            }
        }

        var heads = new List<int>();
        for (int r = 0; r < nrow; r++)
        {
            var ks = new List<int>();
            for (int c = 0; c < ncol; c++)
                if (grid[r, c] is int k && k >= 0) ks.Add(k);
            if (ks.Count > 0 && Np.Mean([.. ks.Select(k => cells[k].Head ? 1.0 : 0.0)]) > 0.5 && heads.Count == r) heads.Add(r);
        }

        var outp = new List<string> { "<table>" };
        var sb = new StringBuilder();
        for (int r = 0; r < nrow; r++)
        {
            string tag = heads.Contains(r) ? "th" : "td";
            sb.Clear().Append("<tr>");
            for (int c = 0; c < ncol; c++)
            {
                int? k = grid[r, c];
                if (k is null)
                {
                    sb.Append('<').Append(tag).Append("></").Append(tag).Append('>');
                }
                else if (k >= 0)
                {
                    TableCell x = cells[k.Value];
                    string attr = (x.R1 > x.R0 ? $" rowspan=\"{x.R1 - x.R0 + 1}\"" : "") + (x.C1 > x.C0 ? $" colspan=\"{x.C1 - x.C0 + 1}\"" : "");
                    string body = string.Join("<br>", CellLines(CellText(words, x.Words, "\n").Split('\n')).Select(Pipeline.Py.HtmlEscape));
                    sb.Append('<').Append(tag).Append(attr).Append('>').Append(body).Append("</").Append(tag).Append('>');
                }
            }

            outp.Add(sb.Append("</tr>").ToString());
        }

        outp.Add("</table>");
        return string.Join("\n", outp);
    }
}
