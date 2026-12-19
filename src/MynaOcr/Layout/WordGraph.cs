using System.Text;
using System.Text.RegularExpressions;
using MynaOcr.Core;

namespace MynaOcr;

/// <summary>
/// One word of WordGraph's input (Python: the dicts <c>structure._words</c> builds: box, text, size, bold, q, ocr,
/// line, seg, pos, nseg, loose). Boxes are Python floats (doubles); the model sees them as float32.
/// </summary>
public sealed class WgWord
{
    public required double[] Box { get; set; }
    public required string Text { get; init; }
    public double Size { get; init; }
    public double Bold { get; init; }
    public int Q { get; init; }
    public bool Ocr { get; init; }
    public long Line { get; init; }
    public long Seg { get; init; }
    public long Pos { get; init; }
    public long NSeg { get; init; } = 1;
    public double[]? Loose { get; set; }

    /// <summary><c>dict(w, box=...)</c>.</summary>
    public WgWord With(double[] box) => new()
    {
        Box = box, Text = Text, Size = Size, Bold = Bold, Q = Q, Ocr = Ocr, Line = Line, Seg = Seg, Pos = Pos, NSeg = NSeg, Loose = Loose,
    };
}

/// <summary>WordGraph's inputs for one page or band (<c>wordgraph.prepare</c>'s result), row-major.</summary>
public sealed record WgInputs(int N, float[] Feats, long[] Ids, long[] Nb, bool[] Nbm, float[] Ef);

/// <summary>
/// Port of <c>wordgraph.py</c>: WordGraph's inputs (word / segment / line cues, the sparse neighbour graph, edge
/// features, ruling-line cues) and the decoding of its outputs (edge probabilities, their aggregation between groups and
/// the agglomerative clustering). The native helpers (<c>wgnb.c</c>, <c>wggap.c</c>, <c>wgrule.c</c>, <c>wgclust.c</c>)
/// are speed-ups of the NumPy fallbacks ported here; the torch network is not ported (the models are ONNX).
/// </summary>
public static partial class WordGraph
{
    public static readonly string[] Classes =
        ["none", "Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header", "Picture", "Section-header", "Table", "Text", "Title"];

    public static readonly IReadOnlyDictionary<string, string> ToLabel = new Dictionary<string, string>
    {
        ["none"] = "text", ["Caption"] = "caption", ["Footnote"] = "footnote", ["Formula"] = "equation", ["List-item"] = "list",
        ["Page-footer"] = "page_furniture", ["Page-header"] = "page_furniture", ["Picture"] = "figure", ["Section-header"] = "heading",
        ["Table"] = "table", ["Text"] = "text", ["Title"] = "heading",
    };

    public const int KNear = 16, KRow = 12, KCol = 12, K = KNear + KRow + KCol;
    public const int NFeat = 51;
    public const int NEdge = 18;
    public const int NFeatV1 = 44;
    public const int ShapeBuckets = 512;
    public const int NLatent = 16;

    private const string Bullet = "•◦▪▫■□●○◆◇►▸‣⁃–—-*·∙➢➤✓✔";
    private const string MathChars = "=+−∑∫√≤≥≈±×÷∂∞∈∉⊂⊆∪∩∀∃∇αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ^_{}\\|<>";

    [GeneratedRegex(@"^(\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\(?[ivxIVX]{1,5}[.)])$", RegexOptions.CultureInvariant)]
    private static partial Regex EnumRe();

    [GeneratedRegex(@"^(fig(ure)?|tab(le)?|chart|exhibit|graph|plate|scheme|source|note|notes)s?\.?$", RegexOptions.CultureInvariant | RegexOptions.IgnoreCase)]
    private static partial Regex CaptionRe();

    [GeneratedRegex(@"^[\d.,%()$€£+\-−]+$", RegexOptions.CultureInvariant)]
    private static partial Regex NumericRe();

    internal static bool IsBullet(string t) => Np.Len(t) == 1 && Bullet.Contains(t, StringComparison.Ordinal);

    /// <summary><c>_shape</c>: TabNet's shape, first 8 characters.</summary>
    public static string Shape(string t)
    {
        string s = TabNet.Shape(t);
        return s.Length > 8 ? s[..8] : s;
    }

    /// <summary><c>_shape_id</c>.</summary>
    public static long ShapeId(string t) => Np.Crc32(Encoding.UTF8.GetBytes(Shape(t))) % ShapeBuckets;

    /// <summary><c>_word_feats</c>: the 14 per-text cues.</summary>
    public static double[] WordFeats(string t)
    {
        int[] cps = Pipeline.Py.CodePoints(t);
        int len = cps.Length;
        double n = Math.Max(len, 1);
        int letters = 0, upperLetters = 0, digits = 0, nonAlnum = 0, math = 0;
        foreach (int c in cps)
        {
            if (PyUnicode.IsAlpha(c))
            {
                letters++;
                if (PyUnicode.IsUpper(c)) upperLetters++;
            }

            if (PyUnicode.IsDigit(c)) digits++;
            if (!PyUnicode.IsAlnum(c)) nonAlnum++;
            if (c < 0x10000 && MathChars.Contains((char)c)) math++;
        }

        double nl = Math.Max(letters, 1);
        return
        [
            Np.Log1p((double)len) / 3.0,
            digits / n,
            letters / n,
            upperLetters / nl,
            nonAlnum / n,
            len == 1 && Bullet.Contains(t, StringComparison.Ordinal) ? 1.0 : 0.0,
            EnumRe().IsMatch(t) ? 1.0 : 0.0,
            t.EndsWith('.') ? 1.0 : 0.0,
            t.EndsWith(':') ? 1.0 : 0.0,
            len > 0 && PyUnicode.IsUpper(cps[0]) ? 1.0 : 0.0,   // t[:1].isupper()
            letters >= 2 && letters == upperLetters ? 1.0 : 0.0,
            NumericRe().IsMatch(t) ? 1.0 : 0.0,
            t.Contains('@') || t.Contains("http", StringComparison.Ordinal) || t.Contains("www.", StringComparison.Ordinal) ? 1.0 : 0.0,
            math / n,
        ];
    }

    // ------------------------------------------------------------------ inputs

    /// <summary>
    /// <c>wordgraph.prepare</c>: feats [N, N_FEAT], ids [N], nb [N, K], nbm [N, K], ef [N, K, N_EDGE].
    /// <paramref name="rules"/>: null (no ruling-line information) or (hr [M, 4], vr [M, 4]) page px.
    /// </summary>
    public static WgInputs Prepare(IReadOnlyList<WgWord> words, double W, double H, (float[][] Hr, float[][] Vr)? rules = null)
    {
        int n = words.Count;
        var b = new float[n * 4];
        var hh = new float[n];
        var size = new float[n];
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < 4; c++) b[i * 4 + c] = (float)words[i].Box[c];
            hh[i] = MathF.Max(b[i * 4 + 3] - b[i * 4 + 1], 1.0f);
            size[i] = (float)Math.Max(words[i].Size, 1.0);
        }

        double med = n > 0 ? FastNp.Median(hh) : 1.0;
        double msz = n > 0 ? FastNp.Median(size) : 1.0;
        var f = new float[n * NFeat];
        if (n == 0) return new WgInputs(0, f, [], [], [], []);
        float medf = (float)med;
        var u = new float[n * 4];
        for (int i = 0; i < u.Length; i++) u[i] = b[i] / medf;
        float Wf = (float)W, Hf = (float)H, W2 = (float)(2 * W), H2 = (float)(2 * H);
        float top = (float)(0.08 * H), bot = (float)(0.92 * H), mszf = (float)msz;
        float f9 = (float)(med / H * 50.0);
        string[] texts = new string[n];
        for (int i = 0; i < n; i++)
        {
            Span<float> r = f.AsSpan(i * NFeat, NFeat);
            float x0 = b[i * 4], y0 = b[i * 4 + 1], x1 = b[i * 4 + 2], y1 = b[i * 4 + 3];
            WgWord w = words[i];
            texts[i] = w.Text;
            r[0] = x0 / Wf;
            r[1] = y0 / Hf;
            r[2] = x1 / Wf;
            r[3] = y1 / Hf;
            r[4] = (x0 + x1) / W2;
            r[5] = (y0 + y1) / H2;
            r[6] = (x1 - x0) / Wf;
            r[7] = MathF.Log(hh[i] / medf);
            r[8] = MathF.Log(size[i] / mszf);
            r[9] = f9;
            r[10] = (float)w.Bold;
            r[11 + (((w.Q % 4) + 4) % 4)] = 1f;
            r[15] = w.Ocr ? 1f : 0f;
            r[16] = y1 < top ? 1f : 0f;
            r[17] = y0 > bot ? 1f : 0f;
            r[18] = W > H ? 1f : 0f;
            double[] wf = WordFeatsCached(w.Text);
            for (int k = 0; k < 14; k++) r[19 + k] = (float)wf[k];
            long pos = w.Pos, nseg = Math.Max(w.NSeg, 1);
            r[33] = pos == 0 ? 1f : 0f;
            r[34] = pos == nseg - 1 ? 1f : 0f;
            r[35] = (float)(Np.Log1p((double)nseg) / 3.0);
            r[40] = (float)((double)pos / Math.Max(nseg - 1, 1));
        }

        // segment-level cues: the segment's first word's bullet / enum / caption cue, and its last word's end
        var first = new Dictionary<long, string>();
        var last = new Dictionary<long, string>();
        for (int i = 0; i < n; i++)
        {
            WgWord w = words[i];
            long nseg = Math.Max(w.NSeg, 1);
            if (w.Pos == 0) first[w.Seg] = texts[i];
            if (w.Pos == nseg - 1) last[w.Seg] = texts[i];
        }

        var cue = new Dictionary<long, (float, float, float, float)>();
        for (int i = 0; i < n; i++)
        {
            long s = words[i].Seg;
            if (!cue.TryGetValue(s, out var cv))
            {
                string t = first.GetValueOrDefault(s, "");
                cv = (IsBullet(t) ? 1f : 0f, EnumRe().IsMatch(t) ? 1f : 0f, CaptionRe().IsMatch(t) ? 1f : 0f,
                    last.GetValueOrDefault(s, "").EndsWith('.') ? 1f : 0f);
                cue[s] = cv;
            }

            int o = i * NFeat;
            (f[o + 36], f[o + 37], f[o + 38], f[o + 39]) = cv;
        }

        // line context: leftmost / rightmost word of its line (lexsort by line, then x0), segments on the line
        long[] line = new long[n];
        long[] seg = new long[n];
        for (int i = 0; i < n; i++) { line[i] = words[i].Line; seg[i] = words[i].Seg; }
        int[] order = [.. Enumerable.Range(0, n).OrderBy(i => line[i]).ThenBy(i => b[i * 4])];
        for (int k = 0; k < n; k++)
        {
            int i = order[k];
            if (k == 0 || line[order[k - 1]] != line[i]) f[i * NFeat + 41] = 1f;
            if (k == n - 1 || line[order[k + 1]] != line[i]) f[i * NFeat + 42] = 1f;
        }

        var segsPerLine = new Dictionary<long, HashSet<long>>();
        for (int i = 0; i < n; i++)
        {
            if (!segsPerLine.TryGetValue(line[i], out var set)) segsPerLine[line[i]] = set = [];
            set.Add(seg[i]);
        }

        for (int i = 0; i < n; i++) f[i * NFeat + 43] = (float)(Np.Log1p((double)segsPerLine[line[i]].Count) / 2.0);
        long[] ids = new long[n];
        for (int i = 0; i < n; i++) ids[i] = ShapeId(texts[i]);
        var (nb, nbm, kind) = Neighbours(u, n);
        var sizeRel = new float[n];
        var bold = new float[n];
        for (int i = 0; i < n; i++)
        {
            sizeRel[i] = size[i] / mszf;
            bold[i] = f[i * NFeat + 10];
        }

        float[] ef = EdgeFeatures(u, n, nb, nbm, kind, line, seg, sizeRel, bold);
        if (rules is { } rl)
        {
            float[] hr = Scale(rl.Hr, medf), vr = Scale(rl.Vr, medf);
            float[] rf = RuleFeats(u, n, hr, vr);
            for (int i = 0; i < n; i++) rf.AsSpan(i * 7, 7).CopyTo(f.AsSpan(i * NFeat + 44, 7));
            float[] re = RuleEdges(u, n, nb, hr, vr);
            for (int e = 0; e < n * K; e++)
            {
                if (nbm[e])
                {
                    ef[e * NEdge + 16] = re[e * 2];
                    ef[e * NEdge + 17] = re[e * 2 + 1];
                }
                else
                {
                    ef.AsSpan(e * NEdge, NEdge).Clear();
                }
            }
        }

        return new WgInputs(n, f, ids, nb, nbm, ef);
    }

    private static float[] Scale(float[][] rules, float med)
    {
        var o = new float[rules.Length * 4];
        for (int r = 0; r < rules.Length; r++)
            for (int c = 0; c < 4; c++) o[r * 4 + c] = rules[r][c] / med;
        return o;
    }

    private static readonly Dictionary<string, double[]> WfCache = [];
    private static readonly Lock WfLock = new();

    private static double[] WordFeatsCached(string t)
    {
        lock (WfLock)
        {
            if (WfCache.TryGetValue(t, out double[]? v)) return v;
        }

        double[] r = WordFeats(t);
        lock (WfLock)
        {
            if (WfCache.Count > 200_000) WfCache.Clear();
            WfCache[t] = r;
        }

        return r;
    }

    /// <summary>
    /// <c>rule_feats</c>: per word [N, 7] (units of the median word height): nearness of a rule just above / below, of a
    /// vertical rule just left / right, log counts of vertical rules crossing its row band and horizontal rules crossing
    /// its column, and the flag that rules were looked for. hr / vr: [M * 4].
    /// </summary>
    public static float[] RuleFeats(float[] u, int n, float[] hr, float[] vr)
    {
        var o = new float[n * 7];
        for (int i = 0; i < n; i++) o[i * 7 + 6] = 1f;
        if (n == 0) return o;
        int nh = hr.Length / 4, nv = vr.Length / 4;
        for (int i = 0; i < n; i++)
        {
            float u0 = u[i * 4], u1 = u[i * 4 + 1], u2 = u[i * 4 + 2], u3 = u[i * 4 + 3];
            float cx = (u0 + u2) / 2, cy = (u1 + u3) / 2;
            float w = MathF.Max(u2 - u0, 0.1f);
            float upBest = 0, dnBest = 0, lBest = 0, rBest = 0, colCount = 0, rowCount = 0;
            for (int r = 0; r < nh; r++)
            {
                float r0 = hr[r * 4], r1 = hr[r * 4 + 1], r2 = hr[r * 4 + 2], r3 = hr[r * 4 + 3];
                float ry = (r1 + r3) / 2;
                float ov = MathF.Min(u2, r2) - MathF.Max(u0, r0);
                bool span = ov > 0.5f * w;
                float up = u1 - ry, dn = ry - u3;
                if (span && up > -0.3f && up < 3.0f) upBest = MathF.Max(upBest, MathF.Exp(-MathF.Max(up, 0f)));
                if (span && dn > -0.3f && dn < 3.0f) dnBest = MathF.Max(dnBest, MathF.Exp(-MathF.Max(dn, 0f)));
                if (r0 <= cx && r2 >= cx && MathF.Abs(ry - cy) < 8.0f) colCount++;
            }

            for (int r = 0; r < nv; r++)
            {
                float r0 = vr[r * 4], r1 = vr[r * 4 + 1], r2 = vr[r * 4 + 2], r3 = vr[r * 4 + 3];
                float rx = (r0 + r2) / 2;
                bool span = r1 <= cy && r3 >= cy;
                float lf = u0 - rx, rt = rx - u2;
                if (span && lf > -0.3f && lf < 6.0f) lBest = MathF.Max(lBest, MathF.Exp(-MathF.Max(lf, 0f) / 2));
                if (span && rt > -0.3f && rt < 6.0f) rBest = MathF.Max(rBest, MathF.Exp(-MathF.Max(rt, 0f) / 2));
                if (span) rowCount++;
            }

            o[i * 7] = upBest;
            o[i * 7 + 1] = dnBest;
            o[i * 7 + 2] = lBest;
            o[i * 7 + 3] = rBest;
            o[i * 7 + 4] = Np.Log1p(rowCount) / 2.0f;
            o[i * 7 + 5] = Np.Log1p(colCount) / 2.0f;
        }

        return o;
    }

    /// <summary>
    /// <c>rule_edges</c> (the NumPy fallback): per word pair [N, K, 2], horizontal rules between the two words' centres
    /// spanning both in x, vertical rules between them spanning both in y (count / 3, at most 1).
    /// </summary>
    public static float[] RuleEdges(float[] u, int n, long[] nb, float[] hr, float[] vr)
    {
        var o = new float[n * K * 2];
        if (n == 0) return o;
        var cx = new float[n];
        var cy = new float[n];
        for (int i = 0; i < n; i++)
        {
            cx[i] = (u[i * 4] + u[i * 4 + 2]) / 2;
            cy[i] = (u[i * 4 + 1] + u[i * 4 + 3]) / 2;
        }

        int nh = hr.Length / 4, nv = vr.Length / 4;
        for (int i = 0; i < n; i++)
        {
            for (int k = 0; k < K; k++)
            {
                int j = (int)nb[i * K + k];
                float xa = MathF.Min(cx[i], cx[j]), xb = MathF.Max(cx[i], cx[j]);
                float ya = MathF.Min(cy[i], cy[j]), yb = MathF.Max(cy[i], cy[j]);
                int ch = 0, cv = 0;
                for (int r = 0; r < nh; r++)
                {
                    float pos = (hr[r * 4 + 1] + hr[r * 4 + 3]) / 2;
                    if (pos > ya && pos < yb && hr[r * 4] <= xa + 0.3f && hr[r * 4 + 2] >= xb - 0.3f) ch++;
                }

                for (int r = 0; r < nv; r++)
                {
                    float pos = (vr[r * 4] + vr[r * 4 + 2]) / 2;
                    if (pos > xa && pos < xb && vr[r * 4 + 1] <= ya + 0.3f && vr[r * 4 + 3] >= yb - 0.3f) cv++;
                }

                o[(i * K + k) * 2] = Math.Clamp(ch / 3.0f, 0f, 1f);
                o[(i * K + k) * 2 + 1] = Math.Clamp(cv / 3.0f, 0f, 1f);
            }
        }

        return o;
    }

    /// <summary>
    /// <c>_neighbours_np</c>: [N, K] neighbour ids (padding: the word itself, masked), mask, kind flags [N, K, 3]
    /// (nearest by gap / in the row band / in the column band; a neighbour found by several kinds takes one slot with all
    /// its flags), neighbours in index order. Which of two words at exactly the same distance is kept when they tie for the
    /// last slot of a kind is not specified by numpy: np.argpartition dispatches to x86-simd-sort's AVX-512 / AVX2 argselect
    /// (or introselect without them), so even Python's answer depends on the CPU. Ties go to the lower index here, as in
    /// the native library (wgnb.c). Everything else is the NumPy fallback's float32 arithmetic.
    /// </summary>
    public static (long[] Nb, bool[] Nbm, float[] Kind) Neighbours(float[] u, int n)
    {
        var nb = new long[n * K];
        var nbm = new bool[n * K];
        var kind = new float[n * K * 3];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < K; k++) nb[i * K + k] = i;
        if (n <= 1) return (nb, nbm, kind);
        var cx = new float[n];
        var cy = new float[n];
        var h = new float[n];
        for (int i = 0; i < n; i++)
        {
            cx[i] = (u[i * 4] + u[i * 4 + 2]) / 2;
            cy[i] = (u[i * 4 + 1] + u[i * 4 + 3]) / 2;
            h[i] = MathF.Max(u[i * 4 + 3] - u[i * 4 + 1], 0.3f);
        }

        int[] takes = [KNear, KRow, KCol];
        var d = new float[3][];
        for (int t = 0; t < 3; t++) d[t] = new float[n];
        var sel = new byte[n];
        var best = new (float D, int J)[KNear];
        for (int i = 0; i < n; i++)
        {
            float ui0 = u[i * 4], ui1 = u[i * 4 + 1], ui2 = u[i * 4 + 2], ui3 = u[i * 4 + 3];
            for (int j = 0; j < n; j++)
            {
                float gx = MathF.Max(0, MathF.Max(u[j * 4] - ui2, ui0 - u[j * 4 + 2]));
                float gy = MathF.Max(0, MathF.Max(u[j * 4 + 1] - ui3, ui1 - u[j * 4 + 3]));
                float dxc = cx[j] - cx[i], dyc = cy[j] - cy[i];
                float dc = (float)Math.Sqrt((double)dxc * dxc + (double)dyc * dyc);
                float hg = (float)Math.Sqrt((double)gx * gx + (double)gy * gy);
                bool row = MathF.Abs(cy[j] - cy[i]) < 0.6f * MathF.Min(h[j], h[i]);
                bool colb = (MathF.Min(ui2, u[j * 4 + 2]) - MathF.Max(ui0, u[j * 4])) > 0 || MathF.Abs(cx[j] - cx[i]) < 1.0f;
                float tie = 0.01f * dc;
                d[0][j] = hg + tie;
                d[1][j] = row ? gx + tie : float.PositiveInfinity;
                d[2][j] = colb ? gy + tie : float.PositiveInfinity;
            }

            Array.Clear(sel);
            for (int t = 0; t < 3; t++)
            {
                float[] dist = d[t];
                dist[i] = float.PositiveInfinity;
                int m = Math.Min(takes[t], n - 1);
                int cnt = 0;
                for (int j = 0; j < n; j++)
                {
                    float v = dist[j];
                    if (!float.IsFinite(v)) continue;
                    if (cnt == m && !(v < best[cnt - 1].D)) continue;   // ties keep the lower index already held
                    int p = cnt < m ? cnt++ : m - 1;
                    while (p > 0 && v < best[p - 1].D)
                    {
                        best[p] = best[p - 1];
                        p--;
                    }

                    best[p] = (v, j);
                }

                for (int q = 0; q < cnt; q++) sel[best[q].J] |= (byte)(1 << t);
            }

            int slot = 0;
            for (int j = 0; j < n && slot < K; j++)
            {
                if (sel[j] == 0) continue;
                int e = i * K + slot;
                nb[e] = j;
                nbm[e] = true;
                for (int t = 0; t < 3; t++) kind[e * 3 + t] = (sel[j] >> t & 1) != 0 ? 1f : 0f;
                slot++;
            }
        }

        return (nb, nbm, kind);
    }

    /// <summary><c>edge_features</c>: [N, K, N_EDGE] (columns 16, 17 are the ruling-line cues, filled by the caller).</summary>
    public static float[] EdgeFeatures(float[] u, int n, long[] nb, bool[] nbm, float[] kind, long[] line, long[] seg, float[] sizeRel, float[] bold)
    {
        var ef = new float[n * K * NEdge];
        float[] gap = WidestGap(u, n, line, nb);
        for (int i = 0; i < n; i++)
        {
            float ui0 = u[i * 4], ui1 = u[i * 4 + 1], ui2 = u[i * 4 + 2], ui3 = u[i * 4 + 3];
            float cxi = (ui0 + ui2) / 2, cyi = (ui1 + ui3) / 2;
            for (int k = 0; k < K; k++)
            {
                int e = i * K + k;
                if (!nbm[e]) continue;
                int j = (int)nb[e];
                float uj0 = u[j * 4], uj1 = u[j * 4 + 1], uj2 = u[j * 4 + 2], uj3 = u[j * 4 + 3];
                float cxj = (uj0 + uj2) / 2, cyj = (uj1 + uj3) / 2;
                float ox = MathF.Min(ui2, uj2) - MathF.Max(ui0, uj0);
                float oy = MathF.Min(ui3, uj3) - MathF.Max(ui1, uj1);
                float wmin = MathF.Max(MathF.Min(ui2 - ui0, uj2 - uj0), 0.3f);
                float hmin = MathF.Max(MathF.Min(ui3 - ui1, uj3 - uj1), 0.3f);
                Span<float> r = ef.AsSpan(e * NEdge, NEdge);
                r[0] = Np.SignedLog(cxj - cxi);
                r[1] = Np.SignedLog(cyj - cyi);
                r[2] = Math.Clamp(ox / wmin, -3f, 1f);
                r[3] = Math.Clamp(oy / hmin, -3f, 1f);
                r[4] = Np.SignedLog(uj0 - ui2);
                r[5] = Np.SignedLog(uj1 - ui3);
                r[6] = Np.SignedLog(uj0 - ui0);
                r[7] = Np.SignedLog(uj2 - ui2);
                r[8] = line[i] == line[j] ? 1f : 0f;
                r[9] = seg[i] == seg[j] ? 1f : 0f;
                r[10] = MathF.Log(sizeRel[j] / sizeRel[i]);
                r[11] = MathF.Abs(bold[i] - bold[j]) < 0.5f ? 1f : 0f;
                r[12] = kind[e * 3];
                r[13] = kind[e * 3 + 1];
                r[14] = kind[e * 3 + 2];
                r[15] = gap[e];
            }
        }

        return ef;
    }

    /// <summary>
    /// <c>_widest_gap</c>: for pairs on one text line, log1p of the widest whitespace between neighbouring words from one
    /// to the other (the cell-boundary cue); -1 otherwise. [N, K].
    /// </summary>
    public static float[] WidestGap(float[] u, int n, long[] line, long[] nb)
    {
        var o = new float[n * K];
        Array.Fill(o, -1f);
        var byLine = new Dictionary<long, List<int>>();
        for (int i = 0; i < n; i++)
        {
            if (!byLine.TryGetValue(line[i], out var l)) byLine[line[i]] = l = [];
            l.Add(i);
        }

        var pos = new int[n];
        var rmat = new float[n][];
        foreach (var ids0 in byLine.Values)
        {
            int[] ids = [.. ids0.OrderBy(i => u[i * 4])];
            int m = ids.Length;
            var R = new float[m * m];
            if (m > 1)
            {
                var g = new float[m - 1];
                float right = u[ids[0] * 4 + 2];
                for (int k = 0; k < m - 1; k++)
                {
                    if (k > 0) right = MathF.Max(right, u[ids[k] * 4 + 2]);
                    g[k] = MathF.Max(u[ids[k + 1] * 4] - right, 0);
                }

                for (int a = 0; a < m - 1; a++)
                {
                    float acc = float.NegativeInfinity;
                    for (int c = a + 1; c < m; c++)
                    {
                        acc = MathF.Max(acc, g[c - 1]);
                        R[a * m + c] = acc;
                        R[c * m + a] = acc;
                    }
                }
            }

            for (int k = 0; k < m; k++)
            {
                pos[ids[k]] = k;
                rmat[ids[k]] = R;
            }
        }

        for (int i = 0; i < n; i++)
        {
            float[] R = rmat[i];
            int m = (int)Math.Sqrt(R.Length);
            for (int k = 0; k < K; k++)
            {
                int j = (int)nb[i * K + k];
                if (line[j] != line[i]) continue;
                o[i * K + k] = Np.Log1p(R[pos[i] * m + pos[j]]);
            }
        }

        return o;
    }

    // ------------------------------------------------------------------ decoding

    /// <summary>
    /// <c>edge_probs_arr</c>: per word pair (a &lt; b), the mean over the directions present of one edge head's
    /// probability, pairs in the order first seen (row-major over nb), sums in float64.
    /// <paramref name="logits"/>: [N, K, 4].
    /// </summary>
    public static (long[] A, long[] B, double[] P) EdgeProbsArr(long[] nb, bool[] nbm, int n, ReadOnlySpan<float> logits, int head)
    {
        var index = new Dictionary<(long, long), int>();
        var a = new List<long>();
        var b = new List<long>();
        var sum = new List<double>();
        var cnt = new List<int>();
        for (int i = 0; i < n; i++)
        {
            for (int k = 0; k < K; k++)
            {
                int e = i * K + k;
                if (!nbm[e]) continue;
                long j = nb[e];
                if (j == i) continue;
                long lo = Math.Min(i, j), hi = Math.Max(i, j);
                double p = Np.Sigmoid(logits[e * 4 + head]);
                if (index.TryGetValue((lo, hi), out int q))
                {
                    sum[q] += p;
                    cnt[q]++;
                }
                else
                {
                    index[(lo, hi)] = a.Count;
                    a.Add(lo);
                    b.Add(hi);
                    sum.Add(0.0 + p);
                    cnt.Add(1);
                }
            }
        }

        var pv = new double[a.Count];
        for (int q = 0; q < pv.Length; q++) pv[q] = sum[q] / cnt[q];
        return ([.. a], [.. b], pv);
    }

    /// <summary>
    /// <c>aggregate_arr</c>: word pairs (a[k], b[k]) with probabilities p[k] -> group pairs (A &lt; B, sum, count) between
    /// the groups <paramref name="assign"/> maps words to, in the order first seen; pairs within one group are dropped.
    /// </summary>
    public static (long[] A, long[] B, double[] Sum, long[] Count) AggregateArr(long[] a, long[] b, double[] p, long[] assign)
    {
        var index = new Dictionary<(long, long), int>();
        var oa = new List<long>();
        var ob = new List<long>();
        var sum = new List<double>();
        var cnt = new List<long>();
        for (int k = 0; k < a.Length; k++)
        {
            long A = assign[a[k]], B = assign[b[k]];
            if (A == B) continue;
            long lo = Math.Min(A, B), hi = Math.Max(A, B);
            if (index.TryGetValue((lo, hi), out int q))
            {
                sum[q] += p[k];
                cnt[q]++;
            }
            else
            {
                index[(lo, hi)] = oa.Count;
                oa.Add(lo);
                ob.Add(hi);
                sum.Add(0.0 + p[k]);
                cnt.Add(1);
            }
        }

        return ([.. oa], [.. ob], [.. sum], [.. cnt]);
    }

    /// <summary>
    /// <c>graph_clusters_py</c>: agglomerative clustering on a sparse graph. Two clusters merge while the mean probability
    /// of the edges observed between them is above <paramref name="thr"/>. Edges: (a, b) -> (sum, count), in dict order;
    /// <paramref name="members"/>: the words each node stands for (default: itself).
    /// </summary>
    public static List<List<int>> GraphClusters(int n, IReadOnlyList<(long A, long B, double Sum, long Count)> pairs, double thr = 0.5,
        IReadOnlyList<IReadOnlyList<int>>? members = null)
    {
        var groups = new List<int>?[n];
        for (int i = 0; i < n; i++) groups[i] = members is null ? [i] : [.. members[i]];
        var adj = new Dictionary<int, (double S, long C)>[n];
        for (int i = 0; i < n; i++) adj[i] = [];
        foreach (var (a0, b0, sp, cp) in pairs)
        {
            int a = (int)a0, b = (int)b0;
            if (a == b) continue;
            foreach (var (x, y) in new[] { (a, b), (b, a) })
            {
                var e = adj[x].GetValueOrDefault(y, (0.0, 0));
                adj[x][y] = (e.S + sp, e.C + cp);
            }
        }

        var heap = new PriorityQueue<(double M, int A, int B), (double M, int A, int B)>(HeapOrder.Instance);
        for (int a = 0; a < n; a++)
            foreach (var (b, (s, c)) in adj[a])
                if (a < b) heap.Enqueue((-s / c, a, b), (-s / c, a, b));
        var alive = new bool[n];
        Array.Fill(alive, true);
        while (heap.Count > 0)
        {
            var (negm, a, b) = heap.Dequeue();
            if (!alive[a] || !alive[b]) continue;
            if (!adj[a].TryGetValue(b, out var e) || Math.Abs(-negm - e.S / e.C) > 1e-9) continue;   // stale entry
            if (-negm <= thr) break;
            groups[a]!.AddRange(groups[b]!);
            groups[b] = null;
            alive[b] = false;
            var adjB = adj[b];
            adj[b] = [];
            foreach (var (y, (s, c)) in adjB)
            {
                if (y == a) continue;
                adj[y].Remove(b);
                var ea = adj[a].GetValueOrDefault(y, (0.0, 0));
                adj[a][y] = (ea.S + s, ea.C + c);
                var ey = adj[y].GetValueOrDefault(a, (0.0, 0));
                adj[y][a] = (ey.S + s, ey.C + c);
            }

            adj[a].Remove(b);
            foreach (var (y, (s, c)) in adj[a])
                heap.Enqueue((-s / c, Math.Min(a, y), Math.Max(a, y)), (-s / c, Math.Min(a, y), Math.Max(a, y)));
        }

        var outp = new List<List<int>>();
        for (int i = 0; i < n; i++)
            if (groups[i] is { } g) outp.Add(g);
        return outp;
    }

    private sealed class HeapOrder : IComparer<(double M, int A, int B)>
    {
        public static readonly HeapOrder Instance = new();

        public int Compare((double M, int A, int B) x, (double M, int A, int B) y)
        {
            int c = x.M.CompareTo(y.M);
            if (c != 0) return c;
            c = x.A.CompareTo(y.A);
            return c != 0 ? c : x.B.CompareTo(y.B);
        }
    }

    /// <summary>
    /// <c>segment_words</c>: text lines and segments of a plain word list (no text layer structure): words chained by
    /// vertical overlap form a line, a line is cut where the gap exceeds seg_gap x its median height.
    /// </summary>
    public static (long[] Line, long[] Seg, long[] Pos, long[] NSeg) SegmentWords(float[][] boxes, double overlap = 0.5, double segGap = 0.75)
    {
        int n = boxes.Length;
        var line = new long[n];
        Array.Fill(line, -1);
        if (n == 0) return ([], [], [], []);
        int[] order = [.. Enumerable.Range(0, n).OrderBy(i => (boxes[i][1] + boxes[i][3]) / 2)];
        var cur = new List<int> { order[0] };
        long lid = 0;
        float ovf = (float)overlap;
        foreach (int i in order.Skip(1))
        {
            float lo = cur.Min(c => boxes[c][1]), hi = cur.Max(c => boxes[c][3]);
            float ov = MathF.Min(hi, boxes[i][3]) - MathF.Max(lo, boxes[i][1]);
            if (ov > ovf * MathF.Min(hi - lo, boxes[i][3] - boxes[i][1]))
            {
                cur.Add(i);
            }
            else
            {
                foreach (int c in cur) line[c] = lid;
                lid++;
                cur = [i];
            }
        }

        foreach (int c in cur) line[c] = lid;
        var seg = new long[n];
        Array.Fill(seg, -1);
        var pos = new long[n];
        var nseg = new long[n];
        Array.Fill(nseg, 1);
        long sid = 0;
        for (long li = 0; li <= lid; li++)
        {
            int[] ids = [.. Enumerable.Range(0, n).Where(i => line[i] == li).OrderBy(i => boxes[i][0])];
            float lh = ids.Length > 0 ? FastNp.Median(ids.Select(i => boxes[i][3] - boxes[i][1]).ToArray()) : 1f;
            var parts = new List<List<int>>();
            var cp = new List<int> { ids[0] };
            float right = boxes[ids[0]][2];
            foreach (int i in ids.Skip(1))
            {
                if (boxes[i][0] - right > (float)(segGap * lh))
                {
                    parts.Add(cp);
                    cp = [];
                }

                cp.Add(i);
                right = MathF.Max(right, boxes[i][2]);
            }

            parts.Add(cp);
            foreach (var p in parts)
            {
                for (int k = 0; k < p.Count; k++)
                {
                    seg[p[k]] = sid;
                    pos[p[k]] = k;
                    nseg[p[k]] = p.Count;
                }

                sid++;
            }
        }

        return (line, seg, pos, nseg);
    }
}
