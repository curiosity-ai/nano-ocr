using System.Text.RegularExpressions;
using MynaOcr.Onnx;

namespace MynaOcr;

/// <summary>
/// Port of <c>ordernet.py</c>: OrderNet (order.onnx), a small learned reading order for a page's body blocks: block and
/// pair features, the net's skew-symmetric scores, and their decoding (<c>refine</c>: xy_cut's order with the net's
/// confident fixes, the default <c>MYNA_ORDER_TAU=0</c>; <c>decode</c>: the full greedy decode, tau &lt; 0).
/// </summary>
public sealed partial class OrderNet
{
    public static readonly string[] Labels = ["text", "heading", "list", "caption", "footnote", "equation", "code", "table", "form", "figure"];
    public static readonly int NF = 18 + Labels.Length + 1 + 2;
    public const int NP = 22;
    public const int MinBlocks = 3;

    private readonly IModelSession _sess;

    /// <summary><c>OrderNet(path, threads, tau)</c>: tau &lt; 0 full decode; tau &gt;= 0 xy_cut order with confident fixes
    /// only (the default 0).</summary>
    public OrderNet(ModelProvider models, string path, double tau = 0)
    {
        _sess = models.Open(path);
        Tau = tau;
    }

    public double Tau { get; }

    private const string CjkNum = "一二三四五六七八九十";

    [GeneratedRegex(@"^[\s【\[(（]*(?:例|第|题|问题|Example|Exercise|Question|Step|Q|Ex\.?)?\s*(?:(\d{1,3})|([一二三四五六七八九十]))\s*(?=[.．、:：)）】\]题章节条课部]|\s)", RegexOptions.CultureInvariant)]
    private static partial Regex EnumRe();

    [GeneratedRegex(@"^[\s(（]*([A-Ha-h])\s*(?=[.．、)）])", RegexOptions.CultureInvariant)]
    private static partial Regex EnumLRe();

    /// <summary><c>enumerator</c>: (kind, value) of the enumerator a block starts with ('3.', '(2)', '例4', '五、', 'B.'):
    /// kinds 1 (digits), 2 (CJK numerals), 3 (letters); (0, 0) when none.</summary>
    public static (int Kind, int Value) Enumerator(string? text)
    {
        Match m = EnumRe().Match(text ?? "");
        if (m.Success)
        {
            if (m.Groups[1].Success)
            {
                int v = 0;
                foreach (char c in m.Groups[1].Value) v = v * 10 + (int)char.GetNumericValue(c);   // int() of Unicode digits
                return (1, v);
            }

            return (2, CjkNum.IndexOf(m.Groups[2].Value[0], StringComparison.Ordinal) + 1);
        }

        m = EnumLRe().Match(text ?? "");
        return m.Success ? (3, char.ToUpperInvariant(m.Groups[1].Value[0]) - 64) : (0, 0);
    }

    /// <summary>
    /// <c>features</c>: (F [N, NF], P [N, N, NP]) float32. boxes page pixels; xyrank[i] = position of block i in xy_cut's
    /// order; splits: xy_cut's cuts; texts: each block's first characters.
    /// </summary>
    public static (float[] F, float[] P) Features(float[][] boxes, IReadOnlyList<string> labels, IReadOnlyList<int> nLines,
        IReadOnlyList<int> nChars, IReadOnlyList<double> meanSize, double W, double H, double unit, bool rtl, long[] xyrank,
        IReadOnlyList<Layout.Split> splits, IReadOnlyList<string>? texts)
    {
        int n = boxes.Length;
        W = Math.Max(W, 1);
        H = Math.Max(H, 1);
        unit = Math.Max(unit, 1.0);
        var x0 = new double[n];
        var y0 = new double[n];
        var x1 = new double[n];
        var y1 = new double[n];
        for (int i = 0; i < n; i++)
        {
            double a0 = boxes[i][0], a1 = boxes[i][1], a2 = boxes[i][2], a3 = boxes[i][3];
            if (rtl) (a0, a2) = (W - a2, W - a0);
            a2 = Math.Max(a2, a0 + 1);
            a3 = Math.Max(a3, a1 + 1);
            (x0[i], y0[i], x1[i], y1[i]) = (a0, a1, a2, a3);
        }

        var w = new double[n];
        var h = new double[n];
        var cx = new double[n];
        var cy = new double[n];
        for (int i = 0; i < n; i++)
        {
            w[i] = x1[i] - x0[i];
            h[i] = y1[i] - y0[i];
            cx[i] = (x0[i] + x1[i]) / 2;
            cy[i] = (y0[i] + y1[i]) / 2;
        }

        double L = x0.Min(), R = x1.Max(), T = y0.Min(), B = y1.Max();
        double bw = Math.Max(R - L, unit), bh = Math.Max(B - T, unit);
        int nf = NF;
        var F = new float[n * nf];
        var en = new (int Kind, int Value)[n];
        for (int i = 0; i < n; i++) en[i] = texts is null ? (0, 0) : Enumerator(texts[i]);
        for (int i = 0; i < n; i++)
        {
            Span<float> r = F.AsSpan(i * nf, nf);
            r[0] = (float)(x0[i] / W);
            r[1] = (float)(y0[i] / H);
            r[2] = (float)(x1[i] / W);
            r[3] = (float)(y1[i] / H);
            r[4] = (float)(cx[i] / W);
            r[5] = (float)(cy[i] / H);
            r[6] = (float)(w[i] / W);
            r[7] = (float)(h[i] / H);
            r[8] = (float)((x0[i] - L) / bw);
            r[9] = (float)((x1[i] - L) / bw);
            r[10] = (float)((y0[i] - T) / bh);
            r[11] = (float)((y1[i] - T) / bh);
            r[12] = (float)(Math.Log(h[i] / unit) / 4);
            r[13] = (float)(Math.Log(w[i] / unit) / 4);
            r[14] = (float)(Np.Log1p((double)nLines[i]) / 3);
            r[15] = (float)(Np.Log1p((double)nChars[i]) / 6);
            double ms = meanSize[i];
            r[16] = ms > 0 ? (float)Math.Clamp(Math.Log(Math.Max(ms, 1e-3) / unit), -2, 2) : 0f;
            r[17] = (float)(xyrank[i] / (double)Math.Max(n - 1, 1));
            int k = Array.IndexOf(Labels, labels[i]);
            r[18 + (k >= 0 ? k : Labels.Length)] = 1;
            r[nf - 2] = en[i].Kind > 0 ? 1 : 0;
            r[nf - 1] = (float)(Np.Log1p((double)en[i].Value) / 3);
        }

        var P = new float[n * n * NP];
        double tol = unit;
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                Span<float> p = P.AsSpan((i * n + j) * NP, NP);
                p[0] = (float)((cx[j] - cx[i]) / W * 4);
                p[1] = (float)((cy[j] - cy[i]) / H * 4);
                p[2] = (float)((x0[j] - x0[i]) / W * 4);
                p[3] = (float)((y0[j] - y0[i]) / H * 4);
                double mw = Math.Min(w[i], w[j]), mh = Math.Min(h[i], h[j]);
                double xov = (Math.Min(x1[i], x1[j]) - Math.Max(x0[i], x0[j])) / mw;
                double yov = (Math.Min(y1[i], y1[j]) - Math.Max(y0[i], y0[j])) / mh;
                p[4] = (float)Math.Clamp(xov, -2, 1);
                p[5] = (float)Math.Clamp(yov, -2, 1);
                p[6] = (float)(Np.SignedLog((y0[j] - y1[i]) / unit) / 3);
                p[7] = (float)(Np.SignedLog((x0[j] - x1[i]) / unit) / 3);
                p[8] = (float)(Np.SignedLog((y1[j] - y0[i]) / unit) / 3);
                p[9] = (float)(Np.SignedLog((x1[j] - x0[i]) / unit) / 3);
                // a block between them (vertically) that spans both their x ranges
                double ux0 = Math.Min(x0[i], x0[j]), ux1 = Math.Max(x1[i], x1[j]);
                double ylo = Math.Min(cy[i], cy[j]), yhi = Math.Max(cy[i], cy[j]);
                bool sp = false;
                for (int k = 0; k < n && !sp; k++)
                {
                    if (k == i || k == j) continue;
                    sp = x0[k] <= ux0 + tol && x1[k] >= ux1 - tol && y0[k] >= ylo && y1[k] <= yhi;
                }

                p[10] = sp ? 1 : 0;
                p[11] = xov > 0.5 ? 1 : 0;
                double drk = xyrank[j] - xyrank[i];
                p[12] = Math.Sign(drk);
                p[13] = (float)(drk / Math.Max(n, 1) * 4);
                p[14] = Math.Abs(drk) == 1 ? 1 : 0;
                p[15] = yov > 0.5 ? 1 : 0;
                bool same = en[i].Kind == en[j].Kind && en[i].Kind > 0;
                p[20] = same && en[j].Value == en[i].Value + 1 ? 1 : 0;
                p[21] = same ? Math.Sign(en[j].Value - en[i].Value) : 0;
            }
        }

        // the xy_cut cut separating i and j (the first made): row / column cut, band width in line units, depth
        for (int d = 0; d < splits.Count; d++)
        {
            Layout.Split s = splits[d];
            var m = new bool[n * n];
            foreach (int a in s.First)
                foreach (int b in s.Second)
                {
                    m[a * n + b] = true;
                    m[b * n + a] = true;
                }

            float v18 = (float)(Np.Log1p(Math.Max(s.Width, 0.0) / unit) / 3), v19 = (float)(1.0 / (1 + d));
            for (int q = 0; q < n * n; q++)
            {
                if (!m[q] || P[q * NP + 16] != 0 || P[q * NP + 17] != 0) continue;
                P[q * NP + 16] = s.Axis == 1 ? 1 : 0;
                P[q * NP + 17] = s.Axis == 0 ? 1 : 0;
                P[q * NP + 18] = v18;
                P[q * NP + 19] = v19;
            }
        }

        for (int i = 0; i < n; i++) P.AsSpan((i * n + i) * NP, NP).Clear();
        return (F, P);
    }

    /// <summary><c>decode</c>: block indices in reading order from skew-symmetric scores S [n, n] (greedy, then adjacent
    /// swaps).</summary>
    public static List<int> Decode(float[] S, int n, long[] xyrank)
    {
        var ls = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double x = -(double)S[i * n + j];
                ls[i * n + j] = i == j ? 0.0 : -(Math.Max(0, x) + Np.Log1p(Math.Exp(-Math.Abs(x))));   // -logaddexp(0, -S)
            }

        var left = new bool[n];
        Array.Fill(left, true);
        var order = new List<int>();
        for (int t = 0; t < n; t++)
        {
            int best = -1;
            double bv = double.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                if (!left[i]) continue;
                double sc = 0;
                for (int j = 0; j < n; j++) sc += ls[i * n + j] * (left[j] ? 1 : 0);
                sc -= 1e-6 * xyrank[i];
                if (best < 0 || sc > bv)
                {
                    best = i;
                    bv = sc;
                }
            }

            order.Add(best);
            left[best] = false;
        }

        for (int r = 0; r < 3; r++)
        {
            bool moved = false;
            for (int k = 0; k < n - 1; k++)
            {
                int a = order[k], c = order[k + 1];
                if (S[c * n + a] > S[a * n + c] + 1e-6)
                {
                    (order[k], order[k + 1]) = (c, a);
                    moved = true;
                }
            }

            if (!moved) break;
        }

        return order;
    }

    /// <summary>
    /// <c>refine</c>: xy_cut's order with only the net's confident fixes: repeatedly move the contiguous run of blocks
    /// whose move raises the order's pairwise score the most, while that gain exceeds tau. Ties go to the earliest
    /// (start, length, target).
    /// </summary>
    public static List<int> Refine(float[] S0, int nS, IReadOnlyList<int> start, double tau, int maxMoves = 0)
    {
        var order = new List<int>(start);
        int n = order.Count;
        if (n < 2) return order;
        int n1 = n + 1;
        var C = new double[n1 * n1];
        var colAcc = new double[n];
        var ahead = new float[n1 * n1 * n1];
        var behind = new float[n1 * n1 * n1];
        for (int it = 0; it < (maxMoves != 0 ? maxMoves : 2 * n); it++)
        {
            // C[1:, 1:] = T.cumsum(0).cumsum(1), T[a, b] = S[order[a], order[b]]
            Array.Clear(C);
            Array.Clear(colAcc);
            for (int a = 0; a < n; a++)
            {
                double rowAcc = 0;
                for (int b = 0; b < n; b++)
                {
                    colAcc[b] = a == 0 ? S0[order[a] * nS + order[b]] : colAcc[b] + S0[order[a] * nS + order[b]];
                    rowAcc = b == 0 ? colAcc[b] : rowAcc + colAcc[b];
                    C[(a + 1) * n1 + b + 1] = rowAcc;
                }
            }

            int k1 = 0, k2 = 0;
            float g1 = float.NegativeInfinity, g2 = float.NegativeInfinity;
            for (int a = 0; a < n1; a++)
                for (int c = 0; c < n1; c++)
                    for (int x = 0; x < n1; x++)
                    {
                        int q = (a * n1 + c) * n1 + x;
                        float va = x < a && a < c
                            ? (float)(C[c * n1 + a] - C[a * n1 + a] - C[c * n1 + x] + C[a * n1 + x])
                            : float.NegativeInfinity;
                        float vb = a < c && c < x
                            ? (float)(C[x * n1 + c] - C[c * n1 + c] - C[x * n1 + a] + C[c * n1 + a])
                            : float.NegativeInfinity;
                        ahead[q] = va;
                        behind[q] = vb;
                        if (va > g1) { g1 = va; k1 = q; }
                        if (vb > g2) { g2 = vb; k2 = q; }
                    }

            double best = tau;
            int kind = 0, bq = 0;
            if (g1 > best + 1e-6)
            {
                best = g1;
                kind = 1;
                bq = k1;
            }

            if (g2 > best + 1e-6)
            {
                best = g2;
                kind = 2;
                bq = k2;
            }

            if (kind == 0) break;
            int A = bq / (n1 * n1), Cc = bq / n1 % n1, t = bq % n1;
            List<int> run = order.GetRange(A, Cc - A);
            order = kind == 1
                ? [.. order[..t], .. run, .. order[t..A], .. order[Cc..]]
                : [.. order[..A], .. order[Cc..t], .. run, .. order[t..]];
        }

        return order;
    }

    /// <summary><c>scores</c>: S [n, n] from F [n, NF] and P [n, n, NP].</summary>
    public float[] Scores(float[] F, float[] P, int n)
    {
        var feeds = new Dictionary<string, Tensor>
        {
            ["F"] = Tensor.FromFloats(F, 1, n, NF),
            ["P"] = Tensor.FromFloats(P, 1, n, n, NP),
        };
        Tensor[] o = _sess.Run(["S"], feeds);
        float[] s = o[0].Floats[..(n * n)].ToArray();
        o[0].Release();
        return s;
    }

    /// <summary><c>OrderNet.__call__</c>: the body blocks' order.</summary>
    public List<int> Order(float[][] boxes, IReadOnlyList<string> labels, IReadOnlyList<int> nLines, IReadOnlyList<int> nChars,
        IReadOnlyList<double> meanSize, double W, double H, double unit, bool rtl, IReadOnlyList<int> xyorder,
        IReadOnlyList<Layout.Split> splits, IReadOnlyList<string>? texts)
    {
        var rank = new long[xyorder.Count];
        for (int k = 0; k < xyorder.Count; k++) rank[xyorder[k]] = k;
        var (F, P) = Features(boxes, labels, nLines, nChars, meanSize, W, H, unit, rtl, rank, splits, texts);
        int n = boxes.Length;
        float[] S = Scores(F, P, n);
        return Tau < 0 ? Decode(S, n, rank) : Refine(S, n, xyorder, Tau);
    }
}
