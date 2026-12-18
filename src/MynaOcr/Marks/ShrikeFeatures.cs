using MynaOcr.Core;
using MynaOcr.Pipeline;

namespace MynaOcr;

/// <summary>
/// Port of <c>shrike/features.py</c>: per-word features from words + rules. For each word, the rules that overlap it
/// horizontally are split into two slots by vertical position (strike: rule centre between 0.25 and 0.80 of the word's
/// loose box height, nearest 0.52; underline: between 0.75 and 1.45, nearest 0.95); each slot gives a fixed-length block
/// (zeros when empty). All arithmetic in double, as Python's.
/// </summary>
public static partial class ShrikeFeatures
{
    /// <summary><c>features.FEATS</c>.</summary>
    public static readonly string[] Feats =
    [
        "present", "rel", "thick_rel", "cover", "len_rel", "over_left", "over_right", "line_cover", "n_words",
        "parallel", "verticals", "col_dist", "colored", "page_frac", "dash", "past_col_left", "past_col_right",
    ];

    /// <summary><c>features.WORD_FEATS</c>.</summary>
    public static readonly string[] WordFeats = ["text_colored", "link", "urlish", "upper_frac", "size_rel", "n_line_words", "from_image"];

    /// <summary><c>features.NAMES</c>.</summary>
    public static readonly string[] Names = [.. Feats.Select(f => "s_" + f), .. Feats.Select(f => "u_" + f), .. WordFeats];

    // Python's max(a, b) / min(a, b): the first argument unless the second is strictly larger / smaller
    private static double PyMax(double a, double b) => b > a ? b : a;
    private static double PyMin(double a, double b) => b < a ? b : a;

    /// <summary><c>features._overlap</c>.</summary>
    private static double Overlap(double a0, double a1, double b0, double b1) => PyMax(0.0, PyMin(a1, b1) - PyMax(a0, b0));

    /// <summary><c>features._cdist</c>: colour distance, 0..1.</summary>
    private static double CDist((int R, int G, int B) a, (int R, int G, int B) b)
    {
        long dr = a.R - b.R, dg = a.G - b.G, db = a.B - b.B;
        return Math.Sqrt(dr * dr + dg * dg + db * db) / 441.7;
    }

    /// <summary><c>features._colored</c>.</summary>
    private static double Colored((int R, int G, int B) c) =>
        Math.Max(c.R, Math.Max(c.G, c.B)) - Math.Min(c.R, Math.Min(c.G, c.B)) > 60 ? 1.0 : 0.0;

    // bisect.bisect_left / bisect_right over a sorted list
    private static int BisectLeft(List<double> a, double x)
    {
        int lo = 0, hi = a.Count;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            if (a[mid] < x) lo = mid + 1;
            else hi = mid;
        }

        return lo;
    }

    private static int BisectRight(List<double> a, double x)
    {
        int lo = 0, hi = a.Count;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            if (x < a[mid]) hi = mid;
            else lo = mid + 1;
        }

        return lo;
    }

    /// <summary>
    /// Port of <c>features.page_features(words, rules, page_wh)</c>: one feature vector (<see cref="Names"/> order) per word.
    /// <paramref name="chosen"/> receives, per word, the rule chosen for each slot (Python's <c>with_rules=True</c>).
    /// </summary>
    public static double[][] PageFeatures(IReadOnlyList<ShrikeWord> words, IReadOnlyList<ShrikeRule> rulesIn, double pageWidth,
        List<(ShrikeRule? Strike, ShrikeRule? Under)>? chosen = null)
    {
        double W = pageWidth;
        List<ShrikeRule> rules = [.. rulesIn.OrderBy(r => (r.Y0 + r.Y1) / 2)];   // sorted(): stable
        var keys = rules.Select(r => (r.Y0 + r.Y1) / 2).ToList();
        var lines = new Dictionary<int, List<ShrikeWord>>();
        var lineOrder = new List<int>();
        foreach (ShrikeWord w in words)
        {
            if (!lines.TryGetValue(w.Line, out var l))
            {
                lines[w.Line] = l = [];
                lineOrder.Add(w.Line);
            }

            l.Add(w);
        }

        var lineExt = new Dictionary<int, (double A, double B, int N)>();
        foreach (int k in lineOrder)
        {
            var v = lines[k];
            double a = v[0].X0, b = v[0].X1;
            foreach (ShrikeWord x in v.Skip(1))
            {
                a = PyMin(a, x.X0);
                b = PyMax(b, x.X1);
            }

            lineExt[k] = (a, b, v.Count);
        }

        // column edges per group of lines that start at about the same x
        var groups = new Dictionary<long, List<(double A, double B, int N)>>();
        foreach (int k in lineOrder)
        {
            var e = lineExt[k];
            long g = Py.Round(e.A / 24);
            if (!groups.TryGetValue(g, out var gl)) groups[g] = gl = [];
            gl.Add(e);
        }

        var colEdge = new Dictionary<long, (double L, double R)>();
        foreach (var (g, v) in groups)
        {
            var lng = v.Where(e => e.N >= 5).Select(e => e.B).ToList();
            if (lng.Count == 0) lng = v.Select(e => e.B).ToList();
            lng.Sort();
            double mn = v[0].A;
            foreach (var e in v.Skip(1)) mn = PyMin(mn, e.A);
            colEdge[g] = (mn, lng[lng.Count / 2]);
        }

        var sizes = words.Select(w => w.Size).ToList();
        sizes.Sort();
        if (sizes.Count == 0) sizes.Add(10.0);
        double medSize = sizes[sizes.Count / 2];
        if (medSize == 0) medSize = 10.0;   // `or 10.0`

        var @out = new double[words.Count][];
        for (int wi = 0; wi < words.Count; wi++)
        {
            ShrikeWord w = words[wi];
            double h = PyMax(w.Y1 - w.Y0, 0.5);
            double size = PyMax(w.Size, 1.0);
            double ww = PyMax(w.X1 - w.X0, 0.5);
            var (lx0, lx1, nlw) = lineExt[w.Line];
            var (bodyL, bodyR) = colEdge[Py.Round(lx0 / 24)];
            int lo = BisectLeft(keys, w.Y0 - 0.6 * h);
            int hi = BisectRight(keys, w.Y1 + 0.6 * h);
            (double D, ShrikeRule R, double Rel, double Ov)? bestS = null, bestU = null;
            for (int ri = lo; ri < hi; ri++)
            {
                ShrikeRule r = rules[ri];
                double ov = Overlap(w.X0, w.X1, r.X0, r.X1);
                if (ov < 0.3 * ww) continue;
                double rel = ((r.Y0 + r.Y1) / 2 - w.Y0) / h;
                if (0.25 <= rel && rel <= 0.80)
                {
                    double d = Math.Abs(rel - 0.52);
                    if (bestS is null || d < bestS.Value.D) bestS = (d, r, rel, ov);
                }

                if (0.75 <= rel && rel <= 1.45)
                {
                    double d = Math.Abs(rel - 0.95);
                    if (bestU is null || d < bestU.Value.D) bestU = (d, r, rel, ov);
                }
            }

            var vec = new double[Names.Length];
            int p = 0;
            chosen?.Add((bestS?.R, bestU?.R));
            foreach (var best in (ReadOnlySpan<(double D, ShrikeRule R, double Rel, double Ov)?>)[bestS, bestU])
            {
                if (best is null)
                {
                    p += Feats.Length;
                    continue;
                }

                var (_, r, rel, ov) = best.Value;
                double rc = (r.Y0 + r.Y1) / 2;
                double lineCov = Overlap(lx0, lx1, r.X0, r.X1) / PyMax(lx1 - lx0, 0.5);
                int nw = 0;
                foreach (ShrikeWord x in lines[w.Line])
                    if (Overlap(x.X0, x.X1, r.X0, r.X1) > 0.3 * PyMax(x.X1 - x.X0, 0.5)) nw++;
                int j0 = BisectLeft(keys, rc - 3 * h), j1 = BisectRight(keys, rc + 3 * h);
                int par = 0;
                for (int q = j0; q < j1; q++)
                    if (!ReferenceEquals(rules[q], r) && Math.Abs(rules[q].X0 - r.X0) < 2 && Math.Abs(rules[q].X1 - r.X1) < 2) par++;
                vec[p++] = 1.0;
                vec[p++] = rel;
                vec[p++] = r.Thick / size;
                vec[p++] = ov / ww;
                vec[p++] = (r.X1 - r.X0) / size;
                vec[p++] = PyMax(0.0, lx0 - r.X0) / size;
                vec[p++] = PyMax(0.0, r.X1 - lx1) / size;
                vec[p++] = lineCov;
                vec[p++] = nw;
                vec[p++] = par;
                vec[p++] = 0.0;
                vec[p++] = CDist(r.Color, w.Color);
                vec[p++] = Colored(r.Color);
                vec[p++] = (r.X1 - r.X0) / W;
                vec[p++] = r.Dash;
                vec[p++] = PyMax(0.0, bodyL - r.X0) / size;
                vec[p++] = PyMax(0.0, r.X1 - bodyR) / size;
            }

            string t = w.Text;
            int letters = 0, upper = 0;
            foreach (int cp in Py.CodePoints(t))
            {
                if (!PyUnicode.IsAlpha(cp)) continue;
                letters++;
                if (PyUnicode.IsUpper(cp)) upper++;
            }

            vec[p++] = Colored(w.Color);
            vec[p++] = w.Link ? 1.0 : 0.0;
            vec[p++] = t.Contains("://", StringComparison.Ordinal) || t.StartsWith("www.", StringComparison.Ordinal) || t.Contains('@') ? 1.0 : 0.0;
            vec[p++] = letters > 0 ? (double)upper / letters : 0.0;
            vec[p++] = w.Size / medSize;
            vec[p++] = nlw;
            vec[p++] = w.Img;
            @out[wi] = vec;
        }

        return @out;
    }
}
