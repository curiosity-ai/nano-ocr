using System.Text;
using NanoOcr.Core;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>
/// Port of <c>lexicon.py</c>: lexicon rescoring of out-of-vocabulary words over the recognizer's top-k scores (CTC
/// forward score of the greedy word against a lexicon-constrained CTC prefix beam search). The Python search runs
/// (the native <c>lexbeam.c</c> gives identical results); the word lists are read from the prebuilt front-coded
/// lists and flags rather than the marisa tries, whose key sets they equal (see <see cref="WordList"/>).
/// </summary>
public sealed partial class Lexicon
{
    /// <summary><c>lexicon.MARGIN</c>.</summary>
    public const double Margin = 4.0;
    /// <summary><c>lexicon.BEAM</c>.</summary>
    public const int Beam = 12;
    /// <summary><c>lexicon.MAX_ED</c>.</summary>
    public const int MaxEd = 2;
    /// <summary><c>lexicon.RANK</c>.</summary>
    public const int Rank = 150000;
    /// <summary><c>lexicon.CONF</c>.</summary>
    public const double Conf = 0.9;
    /// <summary><c>lexicon.PRUNE</c>.</summary>
    public const double Prune = -9.0;
    /// <summary><c>lexicon.NEG</c>.</summary>
    public const double Neg = -1e9;
    /// <summary><c>lexicon.FC_BLOCK</c>.</summary>
    public const int FcBlock = 16;

    private const string Code = "._/\\@#(<[{=0123456789";

    // the word lists are read-only and several recognizers load the same ones (L and H, the four W experts): load once
    private static readonly Dictionary<string, (WordList Set, IReadOnlySet<string> Common)> Cache = [];

    private readonly IReadOnlyList<string> _chars;
    private readonly Dictionary<string, int> _cls = new(StringComparer.Ordinal);
    private readonly bool[] _letter;
    private readonly string[] _low;

    /// <summary>Script "latin" (Latin / Cyrillic / Greek words, case rules) or not ("w": the W scripts' words).</summary>
    public bool Latin { get; }

    /// <summary><c>Lexicon.set</c>: every word (membership and prefix tests). The pipeline assigns it to <see cref="Render.Vocab"/>.</summary>
    public WordList Set { get; }

    /// <summary><c>Lexicon.common</c>: the candidate words (the RANK most frequent Latin words and every Cyrillic / Greek one).</summary>
    public IReadOnlySet<string> Common { get; }

    /// <summary><c>Lexicon.twin_margin</c>: the wider margin for cursive look-alike candidates (the H reader's lexicon), 0 off.</summary>
    public double TwinMargin { get; set; }

    /// <summary>
    /// <c>Lexicon(path, chars, script)</c>. <paramref name="path"/>: the word list (lexicon_L.txt / lexicon_W.txt) or
    /// where it would be, beside its prebuilt files.
    /// </summary>
    public Lexicon(string path, IReadOnlyList<string> chars, string script = "latin")
    {
        Latin = script == "latin";
        string stem = path[..^4];
        string lx = path.Replace("lexicon_L.txt", "lexicon_LX.txt", StringComparison.Ordinal);
        bool useLx = File.Exists(path)
            ? Latin && lx != path && File.Exists(lx)
            : Latin && (File.Exists(stem + ".lx.marisa") || File.Exists(stem + ".lx.words.fc16.npz"));
        string @base = stem + (useLx ? ".lx" : "");
        if (useLx) CyrillicGreek = true;
        string fc = @base + ".words.fc16.npz";
        string flags = @base + $".common{Rank}.flags.npy";
        DateTime newest = new[] { path, useLx ? lx : null }.Where(f => f is not null && File.Exists(f))
            .Select(f => File.GetLastWriteTimeUtc(f!)).DefaultIfEmpty(DateTime.MinValue).Max();
        bool prebuilt = File.Exists(fc) && (!Latin || File.Exists(flags)) && File.GetLastWriteTimeUtc(fc) >= newest;
        string cacheKey = $"{Path.GetFullPath(@base)}|{Latin}|{prebuilt}";
        lock (Cache)
        {
            if (!Cache.TryGetValue(cacheKey, out var lists))
            {
                if (prebuilt)
                {
                    WordList set = WordList.FromFrontCoded(fc);
                    lists = (set, Latin ? set.Subset(NpyArray.LoadNpy(flags).Bytes!) : set);
                }
                else
                {
                    List<string> words = ReadList(path);
                    List<string> extra = useLx ? ReadList(lx) : [];
                    WordList set = WordList.FromWords(words.Concat(extra));
                    lists = (set, Latin ? WordList.FromWords(words.Take(Rank).Concat(extra)) : set);
                }

                Cache[cacheKey] = lists;
            }

            (Set, Common) = lists;
        }

        _chars = chars;
        for (int i = 0; i < chars.Count; i++)
            if (PyText.Len(chars[i]) == 1) _cls[chars[i]] = i + 1;
        _letter = new bool[chars.Count + 1];
        _low = new string[chars.Count + 1];
        for (int i = 0; i < chars.Count; i++)
        {
            string c = chars[i];
            _letter[i + 1] = PyText.Len(c) == 1 && IsLetter(c);
            _low[i + 1] = Latin ? PyText.Lower(c).Replace("’", "'", StringComparison.Ordinal) : c;
        }
    }

    private static List<string> ReadList(string path) =>
        [.. File.ReadAllText(path, Encoding.UTF8).Split('\n').Where(w => w.Length > 0)];

    /// <summary><c>self.isletter(c)</c> on a one-character string (<c>""</c> as Python answers it).</summary>
    public bool IsLetter(string c)
    {
        if (c.Length == 0) return !Latin;   // "" in "\u200c\u200d" is True; "" == "'" and "".isalpha() are False
        int cp = char.ConvertToUtf32(c, 0);
        return Latin ? LatinLetter(cp) : WLetter(cp);
    }

    /// <summary>The letter predicate on code points, for <see cref="Words"/>.</summary>
    public Func<int, bool> IsLetterCp => Latin ? LatinLetter : WLetter;

    /// <summary><c>Lexicon.is_prefix</c>.</summary>
    public bool IsPrefix(string p) => Set.HasKeysWithPrefix(p);

    /// <summary><c>Lexicon.suspicious(w)</c>: w as the recognizer emits it (visual order for "w").</summary>
    public bool Suspicious(string w)
    {
        int[] cps = Py.CodePoints(w);
        if (cps.Length < (Latin ? 3 : 2)) return false;
        foreach (int c in cps)
            if (!(Latin ? LatinLetter(c) : WLetter(c))) return false;
        if (!Latin) return !Set.Contains(w);
        if (PyUnicode.IsUpper(w) && cps.Length <= 5) return false;
        bool upperAfter = false;
        for (int i = 1; i < cps.Length; i++)
            if (PyUnicode.IsUpper(cps[i])) upperAfter = true;
        if (upperAfter && !PyUnicode.IsUpper(w)) return false;
        return !Set.Contains(PyText.Lower(w).Replace("’", "'", StringComparison.Ordinal));
    }

    /// <summary>
    /// <c>Lexicon.line_needs(text, cs)</c>: an out-of-vocabulary word with a letter read below CONF (cs: per-character
    /// confidences, when they align with the text's code points).
    /// </summary>
    public bool LineNeeds(string text, IReadOnlyList<double>? cs = null)
    {
        int[] t = Py.CodePoints(text);
        bool aligned = cs is not null && cs.Count == t.Length;
        int i = 0;
        foreach (string w in Words(text, IsLetterCp))
        {
            int[] wc = Py.CodePoints(w);
            i = IndexOf(t, wc, i);
            string key;
            if (!Latin)
                key = wc.Any(c => c is >= 0x0590 and <= 0x05FF) ? Py.FromCodePoints(wc.Reverse()) : Labels.ToVisual(w);
            else
                key = w;
            if (Suspicious(key))
            {
                if (!aligned) return true;
                double m = double.PositiveInfinity;
                for (int k = i; k < Math.Min(i + wc.Length, cs!.Count); k++) m = Math.Min(m, cs[k]);
                if (m < Conf) return true;
            }

            i += wc.Length;
        }

        return false;
    }

    private static int IndexOf(int[] t, int[] w, int from)
    {
        for (int i = from; i + w.Length <= t.Length; i++)
            if (t.AsSpan(i, w.Length).SequenceEqual(w)) return i;
        throw new InvalidOperationException("substring not found");
    }

    // ------------------------------------------------------------------ scoring (the Python version of lexbeam.c)

    /// <summary>One frame of <c>Lexicon.tables</c>: log P(blank), the top-k classes and scores, the floor, the letter candidates.</summary>
    private readonly record struct Frame(double Lb, long[] Ids, double[] Vs, double Fl, (int C, double V)[] Cands)
    {
        /// <summary><c>d.get(c, fl)</c> (a repeated class keeps its last score, as the dict does).</summary>
        public double Get(long c)
        {
            for (int i = Ids.Length - 1; i >= 0; i--)
                if (Ids[i] == c) return Vs[i];
            return Fl;
        }
    }

    private Frame[] Tables(float[] blank, TopK top, int a, int b)
    {
        var outp = new Frame[Math.Max(b - a, 0)];
        for (int t = a; t < b; t++)
        {
            var ids = new long[top.K];
            var vs = new double[top.K];
            var cands = new List<(int, double)>();
            for (int i = 0; i < top.K; i++)
            {
                ids[i] = top.Index(t, i);
                vs[i] = top.Value(t, i);
                if (ids[i] > 0 && vs[i] >= Prune && _letter[ids[i]]) cands.Add(((int)ids[i], vs[i]));
            }

            outp[t - a] = new Frame(blank[t], ids, vs, vs[^1] - 1.0, [.. cands]);
        }

        return outp;
    }

    /// <summary><c>lexicon._lse</c>.</summary>
    private static double Lse(double a, double b)
    {
        if (a < b) (a, b) = (b, a);
        return b - a < -30 ? a : a + PyMath.Log1p(Math.Exp(b - a));
    }

    /// <summary><c>Lexicon.forward</c>: CTC log P(labels | the table's frames).</summary>
    private static double Forward(Frame[] tab, IReadOnlyList<int> labels)
    {
        var ext = new List<int> { 0 };
        foreach (int c in labels)
        {
            ext.Add(c);
            ext.Add(0);
        }

        int S = ext.Count;
        var al = new double[S];
        Array.Fill(al, Neg);
        al[0] = tab[0].Lb;
        if (S > 1) al[1] = tab[0].Get(ext[1]);
        var skip = new bool[S];
        for (int s = 0; s < S; s++) skip[s] = s >= 2 && ext[s] != 0 && ext[s] != ext[s - 2];
        for (int f = 1; f < tab.Length; f++)
        {
            Frame fr = tab[f];
            var nl = new double[S];
            Array.Fill(nl, Neg);
            for (int s = 0; s < S; s++)
            {
                double v = al[s];
                if (s >= 1) v = Lse(v, al[s - 1]);
                if (skip[s]) v = Lse(v, al[s - 2]);
                if (v > Neg) nl[s] = v + (ext[s] == 0 ? fr.Lb : fr.Get(ext[s]));
            }

            al = nl;
        }

        return S > 1 ? Lse(al[^1], al[^2]) : al[^1];
    }

    /// <summary>An insertion-ordered map, as Python's dict.</summary>
    private sealed class Ordered<TV>
    {
        public readonly List<string> Keys = [];
        public readonly Dictionary<string, TV> Map = new(StringComparer.Ordinal);

        public void Set(string k, TV v)
        {
            if (!Map.ContainsKey(k)) Keys.Add(k);
            Map[k] = v;
        }
    }

    /// <summary><c>Lexicon.search</c>: lexicon-constrained CTC prefix beam search -> complete words, best first.</summary>
    private List<(string Word, double LogP)> Search(Frame[] tab)
    {
        // a beam key is its label sequence, one char per class (classes are < 65536)
        var beams = new Ordered<(double Pb, double Pn)>();
        beams.Set("", (0.0, Neg));
        var lower = new Dictionary<string, string>(StringComparer.Ordinal) { [""] = "" };
        foreach (Frame fr in tab)
        {
            var nb = new Ordered<(double Pb, double Pn)>();
            foreach (string k in beams.Keys)
            {
                var (pb, pn) = beams.Map[k];
                double tot = Lse(pb, pn);
                var (ob, on) = nb.Map.TryGetValue(k, out var e) ? e : (Neg, Neg);
                ob = Lse(ob, tot + fr.Lb);
                if (k.Length > 0) on = Lse(on, pn + fr.Get(k[^1]));
                nb.Set(k, (ob, on));
                string lk = lower[k];
                foreach (var (c, v) in fr.Cands)
                {
                    string s2 = lk + _low[c];
                    if (!IsPrefix(s2)) continue;
                    string k2 = k + (char)c;
                    lower[k2] = s2;
                    var (ob2, on2) = nb.Map.TryGetValue(k2, out var e2) ? e2 : (Neg, Neg);
                    nb.Set(k2, (ob2, Lse(on2, (k.Length > 0 && k[^1] == c ? pb : tot) + v)));
                }
            }

            if (nb.Keys.Count > Beam)
            {
                var kept = nb.Keys.Select((key, i) => (key, i, s: -Lse(nb.Map[key].Pb, nb.Map[key].Pn)))
                    .OrderBy(x => x.s).ThenBy(x => x.i).Take(Beam).ToList();
                beams = new Ordered<(double Pb, double Pn)>();
                foreach (var x in kept) beams.Set(x.key, nb.Map[x.key]);
            }
            else
            {
                beams = nb;
            }
        }

        var outp = new List<(string, double, int)>();
        int n = 0;
        foreach (string k in beams.Keys)
        {
            var (pb, pn) = beams.Map[k];
            if (Common.Contains(lower.GetValueOrDefault(k, "")))
                outp.Add((string.Concat(k.Select(c => _chars[c - 1])), Lse(pb, pn), n++));
        }

        return [.. outp.OrderBy(x => -x.Item2).ThenBy(x => x.Item3).Select(x => (x.Item1, x.Item2))];
    }

    /// <summary><c>lexicon._ed</c>: edit distance over code points.</summary>
    private static int Ed(string a, string b)
    {
        int[] x = Py.CodePoints(a), y = Py.CodePoints(b);
        var p = new int[y.Length + 1];
        for (int j = 0; j <= y.Length; j++) p[j] = j;
        for (int i = 1; i <= x.Length; i++)
        {
            var q = new int[y.Length + 1];
            q[0] = i;
            for (int j = 1; j <= y.Length; j++)
                q[j] = Math.Min(Math.Min(p[j] + 1, q[j - 1] + 1), p[j - 1] + (x[i - 1] != y[j - 1] ? 1 : 0));
            p = q;
        }

        return p[^1];
    }

    private static readonly HashSet<(string, string)> CursiveTwins = BuildTwins();

    private static HashSet<(string, string)> BuildTwins()
    {
        var s = new HashSet<(string, string)>();
        foreach (string p in new[] { "ec", "nu", "nr", "uv", "ao", "ad", "li", "lt", "hb" })
        {
            s.Add((p[0].ToString(), p[1].ToString()));
            s.Add((p[1].ToString(), p[0].ToString()));
        }

        return s;
    }

    /// <summary><c>lexicon._cursive_twin</c>.</summary>
    private static bool CursiveTwin(string w, string cw)
    {
        int[] a = Py.CodePoints(w), b = Py.CodePoints(cw);
        if (a.Length != b.Length || a.Length < 5 || !PyUnicode.IsLower(Py.FromCodePoints(a.Skip(1)))) return false;
        bool any = false;
        for (int i = 0; i < a.Length; i++)
        {
            string x = PyText.Lower(PyText.Chr(a[i])), y = PyText.Lower(PyText.Chr(b[i]));
            if (x == y) continue;
            any = true;
            if (!CursiveTwins.Contains((x, y))) return false;
        }

        return any;
    }

    /// <summary>
    /// <c>Lexicon.fix(blank, topv, topi, n)</c>: one line's top-k outputs (n valid frames) -> (labels [(class, frame)],
    /// changed) after rescoring.
    /// </summary>
    public (List<(int Class, int Frame)> Labels, bool Changed) Fix(float[] blank, TopK top, int n)
    {
        var em = new List<(int Class, int Frame)>();
        long prev = 0;
        for (int t = 0; t < n; t++)
        {
            long k = top.Index(t, 0);
            if (k != prev && k != 0) em.Add(((int)k, t));
            prev = k;
        }

        var chars = em.Select(e => e.Class > 0 && e.Class <= _chars.Count ? _chars[e.Class - 1] : "").ToList();
        var outp = new List<(int, int)>();
        int i = 0;
        bool changed = false;
        while (i < em.Count)
        {
            if (!IsLetter(chars[i]))
            {
                outp.Add(em[i]);
                i++;
                continue;
            }

            int j = i;
            while (j < em.Count && IsLetter(chars[j])) j++;
            string w = string.Concat(chars.GetRange(i, j - i));
            bool joined = (i > 0 && InCode(chars[i - 1])) || (j < em.Count && InCode(chars[j]));
            double minP = double.PositiveInfinity;
            for (int q = i; q < j; q++) minP = Math.Min(minP, Math.Exp(top.Value(em[q].Frame, 0)));
            bool sure = minP >= Conf;
            if (Suspicious(w) && !joined && !sure)
            {
                int a = i > 0 ? em[i - 1].Frame + 1 : 0;
                int b = j < em.Count ? em[j].Frame : n;
                Frame[] tab = Tables(blank, top, a, b);
                double orig = Forward(tab, [.. em.GetRange(i, j - i).Select(e => e.Class)]);
                var best = Search(tab);
                if (best.Count > 0)
                {
                    var (cw, cs) = best[0];
                    var (lw, lc) = Latin ? (PyText.Lower(w), PyText.Lower(cw)) : (w, cw);
                    double tm = TwinMargin;
                    bool okM = cs >= orig - Margin || (tm != 0 && cs >= orig - tm && CursiveTwin(w, cw));
                    if (lc != lw && okM && Ed(lc, lw) <= MaxEd)
                    {
                        int[] cwc = Py.CodePoints(cw);
                        double[] fr = cwc.Length > 1 ? Linspace(em[i].Frame, em[j - 1].Frame, cwc.Length) : [em[i].Frame];
                        for (int q = 0; q < cwc.Length; q++)
                            outp.Add((_cls[PyText.Chr(cwc[q])], (int)Py.Round(fr[q])));
                        changed = true;
                        i = j;
                        continue;
                    }
                }
            }

            outp.AddRange(em.GetRange(i, j - i));
            i = j;
        }

        return (outp, changed);
    }

    // chars[i] in CODE: a substring test, so "" (a class outside the vocabulary) counts, as in Python
    private static bool InCode(string c) => Code.Contains(c, StringComparison.Ordinal);

    /// <summary><c>np.linspace(start, stop, num)</c> (float64, endpoint included).</summary>
    internal static double[] Linspace(double start, double stop, int num)
    {
        var y = new double[num];
        int div = num - 1;
        double delta = stop - start;
        double step = delta / div;
        for (int i = 0; i < num; i++)
            y[i] = step == 0 ? (double)i / div * delta + start : i * step + start;
        y[num - 1] = stop;
        return y;
    }
}
