using NanoOcr.Core;
using NanoOcr.Onnx;

namespace NanoOcr;

/// <summary>
/// Port of <c>tables.py: TableReader</c>: a table block's words -> TabNet (tab.onnx) -> cells, rows, columns -> HTML.
/// A table with more than BAND words is read in bands of whole text lines (pairs across bands are "not related"); the
/// words of one segment stay in one cell unless it has a whitespace gap of KEEP x its height.
/// </summary>
public sealed class TableReader
{
    public const int Band = 300;
    public const double Keep = 0.7;

    private readonly IModelSession _sess;

    public TableReader(ModelProvider models, string onnxPath) => _sess = models.Open(onnxPath);

    /// <summary>
    /// <c>probs</c>: TabNet's pair probabilities [3, n, n] (same cell, row, column) and node probabilities [n, 4]
    /// (head, prh, rspan, cspan), float32.
    /// </summary>
    public (float[] Pair, float[] Node) Probs(IReadOnlyList<TabWord> words)
    {
        int n = words.Count;
        var pl = new float[3 * n * n];
        Array.Fill(pl, -30.0f);
        var nl = new float[n * 4];
        foreach (List<int> g in Bands(words))
        {
            int m = g.Count;
            var (f, ids, u) = TabNet.Features([.. g.Select(i => words[i])]);
            float[] pf = TabNet.PairFeatures(u, m);
            var mask = new bool[m];
            Array.Fill(mask, true);
            var feeds = new Dictionary<string, Tensor>
            {
                ["feats"] = Tensor.FromFloats(f, 1, m, TabNet.NFeat),
                ["ids"] = Tensor.FromLongs(ids, 1, m),
                ["pairf"] = Tensor.FromFloats(pf, 1, m, m, TabNet.NPair),
                ["mask"] = Tensor.FromBools(mask, 1, m),
            };
            Tensor[] o = _sess.Run(["pair", "node"], feeds);
            ReadOnlySpan<float> a = o[0].Floats, b = o[1].Floats;
            for (int k = 0; k < 3; k++)
                for (int x = 0; x < m; x++)
                    for (int y = 0; y < m; y++) pl[(k * n + g[x]) * n + g[y]] = a[(k * m + x) * m + y];
            for (int x = 0; x < m; x++)
                for (int c = 0; c < 4; c++) nl[g[x] * 4 + c] = b[x * 4 + c];
            foreach (Tensor t in o) t.Release();
        }

        for (int i = 0; i < pl.Length; i++) pl[i] = Np.Sigmoid(pl[i]);
        for (int i = 0; i < nl.Length; i++) nl[i] = Np.Sigmoid(nl[i]);
        return (pl, nl);
    }

    /// <summary><c>TableReader.__call__</c>: the HTML of a table block's segments, or null with fewer than two words.</summary>
    public string? Read(IReadOnlyList<Seg> segs)
    {
        var words = new List<TabWord>();
        var wseg = new List<int>();
        for (int k = 0; k < segs.Count; k++)
        {
            foreach (Word w in segs[k].Words)
            {
                if (PyUnicode.Strip(w.Text).Length == 0) continue;
                words.Add(new TabWord(w.Box[0], w.Box[1], w.Box[2], w.Box[3], w.Text));
                wseg.Add(k);
            }
        }

        if (words.Count < 2) return null;
        var (P, node) = Probs(words);
        int n = words.Count;
        var p0 = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) p0[i, j] = P[i * n + j];
        List<List<int>> cells = TabNet.Clusters(p0, TabNet.Thr[0]);
        cells = KeepPieces(cells, words, wseg);
        TableStructure st = TabNet.Decode(words, P, node, cells);
        return TabNet.Html(words, st);
    }

    /// <summary><c>_bands</c>: word indices in groups of about BAND words, cut between text lines.</summary>
    public static List<List<int>> Bands(IReadOnlyList<TabWord> words)
    {
        if (words.Count <= Band) return [[.. Enumerable.Range(0, words.Count)]];
        double[] yc = [.. words.Select(w => (w.Y0 + w.Y1) / 2)];
        double hh = Math.Max(Np.Median([.. words.Select(w => w.Y1 - w.Y0)]), 1.0);
        var groups = new List<List<int>>();
        var cur = new List<int>();
        double? last = null;
        foreach (int i in Enumerable.Range(0, words.Count).OrderBy(i => yc[i]))
        {
            if ((last is null || yc[i] - last.Value > 0.5 * hh) && cur.Count >= Band)
            {
                groups.Add(cur);
                cur = [];
            }

            cur.Add(i);
            last = yc[i];
        }

        groups.Add(cur);
        return groups;
    }

    /// <summary><c>_keep_pieces</c>: a segment whose words fall in several cells, with no gap of KEEP x its height between
    /// them, moves all its words to the cell holding most of them.</summary>
    public static List<List<int>> KeepPieces(List<List<int>> cells, IReadOnlyList<TabWord> words, IReadOnlyList<int> wseg)
    {
        var own = new Dictionary<int, int>();
        for (int k = 0; k < cells.Count; k++)
            foreach (int i in cells[k]) own[i] = k;
        cells = [.. cells.Select(g => g.ToList())];
        var by = new SortedDictionary<int, List<int>>();
        for (int i = 0; i < wseg.Count; i++)
        {
            if (!by.TryGetValue(wseg[i], out var l)) by[wseg[i]] = l = [];
            l.Add(i);
        }

        foreach (var (_, l) in by)
        {
            List<int> ids = [.. l.OrderBy(i => words[i].X0)];
            if (ids.Select(i => own[i]).Distinct().Count() < 2) continue;
            double h = Math.Max(words[ids[0]].Y1 - words[ids[0]].Y0, 1.0);
            double maxGap = double.NegativeInfinity;
            for (int q = 0; q + 1 < ids.Count; q++) maxGap = Math.Max(maxGap, words[ids[q + 1]].X0 - words[ids[q]].X1);
            if (maxGap >= Keep * h) continue;
            var cnt = new List<(int Cell, int N)>();
            foreach (int i in ids)
            {
                int at = cnt.FindIndex(c => c.Cell == own[i]);
                if (at < 0) cnt.Add((own[i], 1));
                else cnt[at] = (own[i], cnt[at].N + 1);
            }

            int tgt = cnt[0].Cell, best = cnt[0].N;
            foreach (var (c, nn) in cnt)
                if (nn > best) (tgt, best) = (c, nn);
            foreach (int i in ids)
            {
                if (own[i] == tgt) continue;
                cells[own[i]].Remove(i);
                cells[tgt].Add(i);
                own[i] = tgt;
            }
        }

        return [.. cells.Where(g => g.Count > 0)];
    }
}
