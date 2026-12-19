using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;

namespace NanoOcr;

/// <summary>
/// One GlyphTree node (Python: the list <c>[char, font, flags, size, x0, y0, x1, y1, ox, oy, is_rule]</c>). The numbers are
/// Python floats holding float32 values; <see cref="Ox"/> / <see cref="Oy"/> are null where Python has None.
/// </summary>
public sealed record class MathNode(string Char, string Font, int Flags, double Size, double X0, double Y0, double X1, double Y1,
    double? Ox, double? Oy, bool IsRule);

/// <summary>GlyphTree's model inputs for one block (Python: the tuple <c>glyphtree.prepare</c> returns).</summary>
public sealed class GlyphTreeInputs
{
    public required int N { get; init; }
    /// <summary>[N, N_FEAT].</summary>
    public required float[] Feats { get; init; }
    /// <summary>[N] character ids.</summary>
    public required long[] Ids { get; init; }
    /// <summary>[N] font buckets.</summary>
    public required long[] Fonts { get; init; }
    /// <summary>[N, K] candidate parents (padding: the node itself).</summary>
    public required long[] Nb { get; init; }
    /// <summary>[N, K] candidate mask.</summary>
    public required bool[] Nbm { get; init; }
    /// <summary>[N, K, N_EDGE] edge features.</summary>
    public required float[] Ef { get; init; }
}

/// <summary>
/// Port of <c>glyphtree.py</c> (the inference half: node features, candidate neighbours, edge features; the network
/// itself is <c>glyphtree_mt.onnx</c>). <c>neighbours</c> follows <c>native/gtnb.c</c>'s exact formulation of the NumPy
/// fallback: the same float32 distances, the K_NEAR / K_LEFT smallest per node with ties broken toward the lower index.
/// </summary>
public static class GlyphTree
{
    public const int KNear = 16, KLeft = 8, K = KNear + KLeft, NFeat = 40, NEdge = 18, FontBuckets = 512, NRel = 11, NVar = 4;
    public const long Unk = 1, PadSym = 0;

    private static readonly Regex[] FontRe =
    [
        new(@"(?i)(cmmi|mathitalic|math-?it|mi$|-mi\b|txmi|pxmi|mathi\b|math-letters-italic|ital|\bit\b|-it$)", RegexOptions.CultureInvariant),
        new(@"(?i)(cmsy|mathsymbols|sy$|txsy|pxsy|symbol|math-symbols|\bsy\b|stixtwomath|mathsy)", RegexOptions.CultureInvariant),
        new(@"(?i)(cmex|ex$|extension|txex|pxex|largesymbols|math-extension)", RegexOptions.CultureInvariant),
        new(@"(?i)(msbm|bbold|dsrom|doublestroke|\bbb\b|blackboard|bbm)", RegexOptions.CultureInvariant),
        new(@"(?i)(eufm|frak|fraktur|yfrak)", RegexOptions.CultureInvariant),
        new(@"(?i)(rsfs|script|eusm|calligra|mathcal|cal\b)", RegexOptions.CultureInvariant),
        new(@"(?i)(bold|bx|-bd|black|heavy|semibold)", RegexOptions.CultureInvariant),
        new(@"(?i)(sans|cmss|ss\d|helvet|arial)", RegexOptions.CultureInvariant),
        new(@"(?i)(cmtt|mono|courier|\btt\b)", RegexOptions.CultureInvariant),
        new(@"(?i)(cmr\d|roman|-regu|regular|serif|times|termes|nimbus|pagella|utopia)", RegexOptions.CultureInvariant),
        new(@"(?i)(msam|amsa)", RegexOptions.CultureInvariant),
        new(@"(?i)(math)", RegexOptions.CultureInvariant),
    ];

    private static readonly Regex Digits = new(@"\d+", RegexOptions.CultureInvariant);
    private const string Delims = "()[]{}|‖⟨⟩⌈⌉⌊⌋⎛⎜⎝⎞⎟⎠⎡⎢⎣⎤⎥⎦⎧⎨⎩⎪⎫⎬⎭";
    private static readonly int[] FlagBits = [0, 1, 2, 3, 5, 6, 16, 17];

    /// <summary><c>glyphtree.font_family</c>: the font name without its design-size digits.</summary>
    public static string FontFamily(string? name) => Digits.Replace(name ?? "", "");

    /// <summary><c>glyphtree.font_bucket</c>: 2 + crc32(family) % 510, 1 without a name.</summary>
    public static int FontBucket(string? name) =>
        string.IsNullOrEmpty(name) ? 1 : 2 + (int)(Crc32(Encoding.UTF8.GetBytes(FontFamily(name))) % (FontBuckets - 2));

    private static readonly uint[] CrcTable = MakeCrcTable();

    private static uint[] MakeCrcTable()
    {
        var t = new uint[256];
        for (uint i = 0; i < 256; i++)
        {
            uint c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }

        return t;
    }

    /// <summary><c>zlib.crc32</c>.</summary>
    internal static uint Crc32(ReadOnlySpan<byte> data)
    {
        uint c = 0xFFFFFFFFu;
        foreach (byte x in data) c = CrcTable[(c ^ x) & 0xFF] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }

    /// <summary><c>glyphtree._char_feats</c>.</summary>
    internal static float[] CharFeats(string c)
    {
        var f = new float[10];
        if (c.Length == 0) return f;
        int o = char.IsHighSurrogate(c[0]) && c.Length > 1 && char.IsLowSurrogate(c[1]) ? char.ConvertToUtf32(c[0], c[1]) : c[0];
        string cat = PyUnicode.Category(o);
        f[0] = PyUnicode.IsAlpha(c) ? 1 : 0;
        f[1] = PyUnicode.IsDigit(c) ? 1 : 0;
        f[2] = PyUnicode.IsUpper(c) ? 1 : 0;
        f[3] = (o >= 0x370 && o <= 0x3FF) || (o >= 0x1D6A8 && o <= 0x1D7CB) ? 1 : 0;
        f[4] = cat == "Sm" ? 1 : 0;
        f[5] = cat.StartsWith('P') ? 1 : 0;
        f[6] = cat is "Mn" or "Me" ? 1 : 0;
        f[7] = cat.StartsWith('S') && cat != "Sm" ? 1 : 0;
        f[8] = o >= 0x1D400 && o <= 0x1D7FF ? 1 : 0;
        f[9] = Delims.Contains(c, StringComparison.Ordinal) ? 1 : 0;
        return f;
    }

    /// <summary><c>glyphtree.prepare</c>: model inputs for one block.</summary>
    public static GlyphTreeInputs Prepare(IReadOnlyList<MathNode> nodes, IReadOnlyDictionary<string, long> vocab)
    {
        int n = nodes.Count;
        // node_arrays (float32)
        var b = new float[n * 4];
        var oy = new float[n];
        var sz = new float[n];
        var rule = new bool[n];
        for (int i = 0; i < n; i++)
        {
            MathNode nd = nodes[i];
            b[4 * i] = (float)nd.X0; b[4 * i + 1] = (float)nd.Y0; b[4 * i + 2] = (float)nd.X1; b[4 * i + 3] = (float)nd.Y1;
            oy[i] = nd.Oy is double v ? (float)v : float.NaN;
            sz[i] = (float)nd.Size;   // nd[3] or 0.0
            rule[i] = nd.IsRule;
        }

        var glyphSz = new List<float>();
        for (int i = 0; i < n; i++)
            if (!rule[i] && sz[i] > 0) glyphSz.Add(sz[i]);
        double unit = glyphSz.Count > 0 ? FastNp.Median(glyphSz.ToArray()) : 10.0;
        unit = System.Math.Max(unit, 1.0);
        float unitF = (float)unit;
        var s = new float[n];
        var w = new float[n];
        var h = new float[n];
        var oyf = new float[n];
        for (int i = 0; i < n; i++)
        {
            s[i] = sz[i] > 0 ? sz[i] : unitF;
            w[i] = b[4 * i + 2] - b[4 * i];
            h[i] = b[4 * i + 3] - b[4 * i + 1];
            oyf[i] = float.IsNaN(oy[i]) ? b[4 * i + 3] : oy[i];
        }

        var f = new float[n * NFeat];
        float x0 = 0, y0 = 0;
        if (n > 0)
        {
            x0 = float.PositiveInfinity; y0 = float.PositiveInfinity;
            for (int i = 0; i < n; i++) { x0 = MathF.Min(x0, b[4 * i]); y0 = MathF.Min(y0, b[4 * i + 1]); }
        }

        float u40 = (float)(40 * unit);
        var fontRows = new Dictionary<string, float[]>();
        var flagRows = new Dictionary<int, float[]>();
        var charRows = new Dictionary<string, float[]>();
        var buckets = new Dictionary<string, long>();
        var ids = new long[n];
        var fonts = new long[n];
        long ruleId = vocab.TryGetValue("<rule>", out long r0) ? r0 : Unk;
        for (int i = 0; i < n; i++)
        {
            int o = i * NFeat;
            f[o] = (float)System.Math.Log(s[i] / unitF);
            f[o + 1] = w[i] / s[i];
            f[o + 2] = h[i] / s[i];
            f[o + 3] = (oyf[i] - b[4 * i + 1]) / s[i];
            f[o + 4] = (b[4 * i + 3] - oyf[i]) / s[i];
            f[o + 5] = rule[i] ? 1 : 0;
            f[o + 6] = float.IsNaN(oy[i]) ? 1 : 0;
            f[o + 7] = rule[i] ? Log1P(w[i] / unitF) : 0f * Log1P(w[i] / unitF);
            f[o + 8] = (b[4 * i] - x0) / u40;
            f[o + 9] = (b[4 * i + 1] - y0) / u40;
            MathNode nd = nodes[i];
            string name = nd.Font ?? "";
            if (!fontRows.TryGetValue(name, out float[]? row))
            {
                row = new float[FontRe.Length];
                for (int k = 0; k < FontRe.Length; k++) row[k] = FontRe[k].IsMatch(name) ? 1 : 0;
                fontRows[name] = row;
            }

            row.CopyTo(f.AsSpan(o + 10, 12));
            if (!flagRows.TryGetValue(nd.Flags, out row))
            {
                row = new float[8];
                for (int k = 0; k < 8; k++) row[k] = (nd.Flags >> FlagBits[k]) & 1;
                flagRows[nd.Flags] = row;
            }

            row.CopyTo(f.AsSpan(o + 22, 8));
            if (!charRows.TryGetValue(nd.Char, out row)) charRows[nd.Char] = row = CharFeats(nd.Char);
            row.CopyTo(f.AsSpan(o + 30, 10));
            ids[i] = nd.IsRule ? ruleId : vocab.TryGetValue(nd.Char, out long id) ? id : Unk;
            if (nd.IsRule) fonts[i] = 0;
            else
            {
                if (!buckets.TryGetValue(name, out long fb)) buckets[name] = fb = FontBucket(name);
                fonts[i] = fb;
            }
        }

        var (nb, nbm, kind) = Neighbours(b, h, n);
        float[] ef = EdgeFeatures(b, oyf, s, rule, nb, nbm, kind, n);
        return new GlyphTreeInputs { N = n, Feats = f, Ids = ids, Fonts = fonts, Nb = nb, Nbm = nbm, Ef = ef };
    }

    private static float Log1P(float v) => (float)System.Math.Log(1.0 + v);

    /// <summary><c>np.sign(v) * np.log1p(np.abs(v))</c> in float32.</summary>
    private static float Sl(float v) => MathF.Sign(v) * Log1P(MathF.Abs(v));

    /// <summary>
    /// <c>glyphtree.neighbours</c>: per node the K_NEAR nearest by box gap and the K_LEFT nearest to its left whose
    /// vertical extent overlaps its own; slots in ascending node index; padding: the node itself, masked.
    /// -> nb [N, K], nbm [N, K], kind [N, K, 2].
    /// </summary>
    public static (long[] Nb, bool[] Nbm, float[] Kind) Neighbours(float[] b, float[] h, int n)
    {
        var nb = new long[n * K];
        var nbm = new bool[n * K];
        var kind = new float[n * K * 2];
        for (int o = 0; o < n * K; o++) nb[o] = o / K;
        if (n <= 1) return (nb, nbm, kind);
        int mn = System.Math.Min(KNear, n - 1), ml = System.Math.Min(KLeft, n - 1);
        Span<float> ld = stackalloc float[mn];
        Span<int> lj = stackalloc int[mn];
        Span<float> rd = stackalloc float[ml];
        Span<int> rj = stackalloc int[ml];
        Span<int> sj = stackalloc int[mn + ml];
        Span<byte> sk = stackalloc byte[2 * (mn + ml)];
        for (int i = 0; i < n; i++)
        {
            float bi0 = b[4 * i], bi1 = b[4 * i + 1], bi2 = b[4 * i + 2], bi3 = b[4 * i + 3];
            float hhi = MathF.Max(h[i], 0.5f);
            float vthr = -0.1f * hhi;
            int cn = 0, cl = 0;
            for (int j = 0; j < n; j++)
            {
                if (j == i) continue;
                float bj0 = b[4 * j], bj1 = b[4 * j + 1], bj2 = b[4 * j + 2], bj3 = b[4 * j + 3];
                float gx = MathF.Max(0f, MathF.Max(bj0 - bi2, bi0 - bj2));
                float gy = MathF.Max(0f, MathF.Max(bj1 - bi3, bi1 - bj3));
                float dn = float.Hypot(gx, gy) + 0.001f * MathF.Abs(bj0 - bi0);
                Insert(ld, lj, ref cn, dn, j);
                float lo = MathF.Min(bj3, bi3) - MathF.Max(bj1, bi1);
                if (lo > vthr && bj0 < bi0)
                    Insert(rd, rj, ref cl, MathF.Max(0f, bi0 - bj2), j);
            }

            int ns = 0;
            for (int q = 0; q < cn + cl; q++)
            {
                int k = q < cn ? 0 : 1;
                float d = q < cn ? ld[q] : rd[q - cn];
                int jj = q < cn ? lj[q] : rj[q - cn];
                if (!float.IsFinite(d)) continue;
                int at = -1;
                for (int t = 0; t < ns; t++)
                    if (sj[t] == jj) { at = t; break; }
                if (at < 0) { at = ns++; sj[at] = jj; sk[2 * at] = 0; sk[2 * at + 1] = 0; }
                sk[2 * at + k] = 1;
            }

            // slots in ascending node index (insertion sort, as gtnb.c)
            for (int a = 1; a < ns; a++)
            {
                int v = sj[a];
                byte k0 = sk[2 * a], k1 = sk[2 * a + 1];
                int c = a;
                while (c > 0 && sj[c - 1] > v) { sj[c] = sj[c - 1]; sk[2 * c] = sk[2 * c - 2]; sk[2 * c + 1] = sk[2 * c - 1]; c--; }
                sj[c] = v; sk[2 * c] = k0; sk[2 * c + 1] = k1;
            }

            for (int t = 0; t < ns && t < K; t++)
            {
                int o = i * K + t;
                nb[o] = sj[t];
                nbm[o] = true;
                kind[2 * o] = sk[2 * t];
                kind[2 * o + 1] = sk[2 * t + 1];
            }
        }

        return (nb, nbm, kind);
    }

    /// <summary>Keeps the m smallest (distance, index) pairs, ties to the lower index.</summary>
    private static void Insert(Span<float> d, Span<int> j, ref int cnt, float dist, int idx)
    {
        int m = d.Length;
        int c = cnt;
        if (c == m && !Lt(dist, idx, d[c - 1], j[c - 1])) return;
        int p = c < m ? c : m - 1;
        while (p > 0 && Lt(dist, idx, d[p - 1], j[p - 1])) { d[p] = d[p - 1]; j[p] = j[p - 1]; p--; }
        d[p] = dist; j[p] = idx;
        if (c < m) cnt = c + 1;
    }

    private static bool Lt(float d, int j, float e, int k) => d < e || (d == e && j < k);

    /// <summary><c>glyphtree.edge_features</c>: [N, K, N_EDGE].</summary>
    public static float[] EdgeFeatures(float[] b, float[] oy, float[] s, bool[] rule, long[] nb, bool[] nbm, float[] kind, int n)
    {
        var ef = new float[n * K * NEdge];
        for (int i = 0; i < n; i++)
        {
            float u = s[i];
            float bi0 = b[4 * i], bi1 = b[4 * i + 1], bi2 = b[4 * i + 2], bi3 = b[4 * i + 3];
            float cyi = (bi1 + bi3) / 2, cxi = (bi0 + bi2) / 2;
            for (int k = 0; k < K; k++)
            {
                int slot = i * K + k;
                if (!nbm[slot]) continue;   // ef[~nbm] = 0
                int j = (int)nb[slot];
                float bj0 = b[4 * j], bj1 = b[4 * j + 1], bj2 = b[4 * j + 2], bj3 = b[4 * j + 3];
                float cyj = (bj1 + bj3) / 2, cxj = (bj0 + bj2) / 2;
                float wmin = MathF.Max(MathF.Min(bi2 - bi0, bj2 - bj0), 0.3f);
                float hmin = MathF.Max(MathF.Min(bi3 - bi1, bj3 - bj1), 0.3f);
                float ox = MathF.Min(bi2, bj2) - MathF.Max(bi0, bj0);
                float oyv = MathF.Min(bi3, bj3) - MathF.Max(bi1, bj1);
                Span<float> e = ef.AsSpan(slot * NEdge, NEdge);
                e[0] = Sl((bj0 - bi0) / u);
                e[1] = Sl((bj2 - bi2) / u);
                e[2] = Sl((bi0 - bj2) / u);
                e[3] = Sl((cxj - cxi) / u);
                e[4] = Sl((cyj - cyi) / u);
                e[5] = Sl((oy[j] - oy[i]) / u);
                e[6] = Sl((bj1 - bi1) / u);
                e[7] = Sl((bj3 - bi3) / u);
                e[8] = (float)System.Math.Log(s[j] / s[i]);
                e[9] = System.Math.Clamp(ox / wmin, -3f, 1f);
                e[10] = System.Math.Clamp(oyv / hmin, -3f, 1f);
                e[11] = rule[j] ? 1 : 0;
                e[12] = kind[2 * slot];
                e[13] = kind[2 * slot + 1];
                float d = j - i;
                e[14] = Sl(d);
                e[15] = d == -1 ? 1 : 0;
                e[16] = d == 1 ? 1 : 0;
                e[17] = Sl((bj0 - bi2) / u);
            }
        }

        return ef;
    }
}
