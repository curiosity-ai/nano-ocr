using System.Text;
using MynaOcr.Core;
using MynaOcr.Pipeline;

namespace MynaOcr;

/// <summary>
/// Port of <c>scriptfix.py</c>: per-word Latin / Cyrillic / Greek consistency for L / H lines, modern-Greek breathing
/// removal, and the page-level Romanian cedilla / comma-below convention. Every change is one code point for one.
/// </summary>
public static class ScriptFix
{
    private static Dictionary<int, int> Zip(string a, string b)
    {
        int[] x = Py.CodePoints(a), y = Py.CodePoints(b);
        var d = new Dictionary<int, int>();
        for (int i = 0; i < Math.Min(x.Length, y.Length); i++) d[x[i]] = y[i];
        return d;
    }

    private static Dictionary<int, int> Inv(Dictionary<int, int> d)
    {
        var r = new Dictionary<int, int>();
        foreach (var (k, v) in d) r[v] = k;
        return r;
    }

    private static readonly Dictionary<int, int> CL = Zip("АВСЕНКМОРТХУаеосрхуіІјѕп", "ABCEHKMOPTXYaeocpxyiIjsn");
    private static readonly Dictionary<int, int> GL = Zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧον", "ABEZHIKMNOPTYXov");
    private static readonly Dictionary<int, int> GC = Zip("ΑΒΕΗΚΜΟΡΤΧο", "АВЕНКМОРТХо");
    private static readonly Dictionary<int, int> LC = Inv(CL), LG = Inv(GL), CG = Inv(GC);

    private static readonly Dictionary<(string, string), Dictionary<int, int>> To = new()
    {
        [("Cyrl", "Latn")] = CL, [("Grek", "Latn")] = GL, [("Grek", "Cyrl")] = GC,
        [("Latn", "Cyrl")] = LC, [("Latn", "Grek")] = LG, [("Cyrl", "Grek")] = CG,
    };

    private static readonly HashSet<int> Ambig = [.. CL.Keys, .. GL.Keys, .. GC.Keys, .. LC.Keys, .. LG.Keys, .. CG.Keys];

    /// <summary><c>scriptfix.STRONG_MIN</c>, <c>STRONG_SHARE</c>.</summary>
    public const int StrongMin = 5;
    public const double StrongShare = 0.7;

    /// <summary><c>scriptfix.CEDILLA_AGREE</c> (<c>MYNA_CEDILLA_AGREE</c> default).</summary>
    public const double CedillaAgree = 0.8;

    /// <summary><c>scriptfix.script(c)</c>.</summary>
    public static string? Script(int o)
    {
        if (!PyUnicode.IsAlpha(o)) return null;
        if (o is >= 0x0400 and <= 0x052F) return "Cyrl";
        if (o is >= 0x0370 and <= 0x03FF or >= 0x1F00 and <= 0x1FFF) return "Grek";
        if (o < 0x0250 || o is >= 0x1E00 and <= 0x1EFF) return "Latn";
        return null;
    }

    /// <summary><c>scriptfix._major</c>.</summary>
    private static string? Major(IEnumerable<int> chars, bool strong = false)
    {
        var n = new List<(string S, int N)>();   // insertion-ordered counts, as Python's dict
        foreach (int c in chars)
        {
            string? s = Script(c);
            if (s is null || Ambig.Contains(c)) continue;
            int i = n.FindIndex(e => e.S == s);
            if (i < 0) n.Add((s, 1));
            else n[i] = (s, n[i].N + 1);
        }

        if (n.Count == 0) return null;
        var best = n[0];
        foreach (var e in n)
            if (e.N > best.N) best = e;
        int total = n.Sum(e => e.N);
        if (strong && (best.N < StrongMin || best.N < StrongShare * total)) return null;
        return best.S;
    }

    /// <summary><c>scriptfix._mono</c>: a Greek letter with a breathing -> without it (any accent kept as tonos).</summary>
    private static int Mono(int c)
    {
        int[] d = Py.CodePoints(PyNormalize.Nfd(PyText.Chr(c)));
        if (d.Length == 1 || !d.Skip(1).Any(m => m is 0x313 or 0x314)) return c;
        var keep = d.Skip(1).Where(m => m is 0x301 or 0x308);
        int[] o = Py.CodePoints(PyNormalize.Nfc(Py.FromCodePoints([d[0], .. keep])));
        return o.Length == 1 ? o[0] : c;
    }

    /// <summary><c>scriptfix.fix_line</c>.</summary>
    public static string FixLine(string text)
    {
        if (string.IsNullOrEmpty(text)) return text;
        int[] cps = Py.CodePoints(text);
        string? lineS = Major(cps, strong: true);
        int[] outp = (int[])cps.Clone();
        for (int i = 0; i < cps.Length;)
        {
            if (!IsWordChar(cps[i]))
            {
                i++;
                continue;
            }

            int j = i;
            while (j < cps.Length && IsWordChar(cps[j])) j++;
            var w = cps.AsSpan(i, j - i);
            var letters = new List<int>();
            bool digit = false;
            foreach (int c in w)
            {
                if (PyUnicode.IsAlpha(c)) letters.Add(c);
                if (PyUnicode.IsDigit(c)) digit = true;
            }

            if (letters.Count > 0)
            {
                string? own = Major(letters);
                string? tgt = own is null ? (digit ? "Latn" : lineS) : digit && own == "Latn" ? "Latn" : own;
                if (tgt is not null)
                {
                    for (int k = 0; k < w.Length; k++)
                    {
                        string? s = Script(w[k]);
                        if (s is not null && s != tgt && To.TryGetValue((s, tgt), out var map) && map.TryGetValue(w[k], out int r))
                            outp[i + k] = r;
                    }
                }
            }

            i = j;
        }

        var greek = outp.Where(c => Script(c) == "Grek").ToList();
        bool poly = greek.Any(c => Py.CodePoints(PyNormalize.Nfd(PyText.Chr(c))).Skip(1).Any(m => m is 0x300 or 0x342 or 0x345));
        if (greek.Count >= 4 && !poly)
            for (int k = 0; k < outp.Length; k++)
                if (outp[k] is >= 0x1F00 and <= 0x1FFF) outp[k] = Mono(outp[k]);
        return Py.FromCodePoints(outp);
    }

    // _WORD = [^\W_]+ : Python's \w minus the underscore, i.e. str.isalnum()
    private static bool IsWordChar(int c) => c != '_' && PyRe.IsWord(c);

    private static readonly Dictionary<char, char> Ced2Com = new() { ['ş'] = 'ș', ['ţ'] = 'ț', ['Ş'] = 'Ș', ['Ţ'] = 'Ț' };
    private static readonly Dictionary<char, char> Com2Ced = Ced2Com.ToDictionary(kv => kv.Value, kv => kv.Key);

    /// <summary><c>scriptfix.fix_page_cedilla</c>.</summary>
    public static List<string> FixPageCedilla(List<string> texts)
    {
        int ced = 0, com = 0;
        foreach (string t in texts)
            foreach (char c in t)
            {
                if (Ced2Com.ContainsKey(c)) ced++;
                if (Com2Ced.ContainsKey(c)) com++;
            }

        if (ced + com < 3 || ced == com || !(ced > 0 && com > 0)) return texts;
        if (Math.Max(ced, com) < CedillaAgree * (ced + com)) return texts;
        var m = ced > com ? Com2Ced : Ced2Com;
        return [.. texts.Select(t =>
        {
            var sb = new StringBuilder(t.Length);
            foreach (char c in t) sb.Append(m.GetValueOrDefault(c, c));
            return sb.ToString();
        })];
    }
}
