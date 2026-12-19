using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>
/// Port of <c>route.py</c>'s module-level constants and functions (the class is <see cref="RoutedRecognizer"/>). Every
/// <c>MYNA_*</c> switch is its default; branches only a non-default value reaches (line-isolated padding, the
/// handwriting gate's two-tier routing, word-span splicing, the H lexicon skip, the line-only second read) are not
/// ported.
/// </summary>
public static class Route
{
    /// <summary><c>route.GROUPS</c>.</summary>
    public static readonly string[] Groups = ["L", "C", "W"];

    public const int RW = 320;
    public const int RWin = 2;
    public const int RouterBatch = 32;
    public const double Page = 1.0;
    public const double Sure = 0.9;
    public const bool R6Fix = true;
    public const double R6Sure = 0.95;
    public const int FbNative = 2;
    public const double FbMargin = 0;
    public const double FbMarginHi = 0;
    public const double FbPageW = 0.05;
    public const double Garb = 0.45;
    public const double GarbConf = 0.85;
    public const double GarbGain = 0.05;
    public const double FbLazy = 0.8;
    public const double FbP6Min = 2;
    public const double HwConf = 0.995;
    public const double HwGain = 0.0;
    public const bool HwSymKeep = true;
    public const bool HwLexArb = true;
    public const double HwTwinMargin = 5.2;
    public const bool Homoglyph = true;
    public const bool HwDiac = true;
    public const bool CjkRescue = true;
    public const double CjkConf = 0.95;
    public const double CjkPage = 0.15;
    public const double CjkPc = 0;
    public const double CjkGain = 0.0;
    public const bool WRescue = true;
    public const double WConf = 0.95;
    public const double WPage = 0.3;
    public const double WPc = 0.01;
    public const double WGain = 0.0;
    public const double ExpertSlack = 1.0;
    public const bool ScriptFixOn = true;
    public const int VarMin = 5;
    public const double VarRatio = 4.0;
    public const double TallPage = 0.3;
    public static readonly HashSet<string> TallKeys = ["W_wsea", "W_winb"];
    public const int ExpertMin = 4;
    public const bool ExpertAfterCjk = true;
    public const bool KoMin1 = true;

    /// <summary><c>route.EXPERTS</c>: group -> {tag: code point ranges}, in Python's order.</summary>
    public static readonly (string Group, (string Tag, (int Lo, int Hi)[] Ranges)[] Tags)[] Experts =
    [
        ("W", [
            ("wsea", [(0x0E00, 0x0EFF), (0x1780, 0x17FF), (0x19E0, 0x19FF), (0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)]),
            ("wina", [(0x0900, 0x0B7F), (0xA8E0, 0xA8FF)]),
            ("winb", [(0x0B80, 0x0DFF)]),
            ("woth", [(0x0590, 0x05FF), (0xFB1D, 0xFB4F), (0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF),
                      (0xFE70, 0xFEFF), (0x1200, 0x139F), (0x2D80, 0x2DDF), (0xAB00, 0xAB2F), (0x0530, 0x058F), (0x10A0, 0x10FF),
                      (0x2D00, 0x2D2F), (0x1C90, 0x1CBF)]),
        ]),
        ("C", [
            ("k", [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF)]),
            ("h", [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x2FA1F)]),
        ]),
    ];

    /// <summary><c>route.EXPERT_EXCLUDE</c>.</summary>
    public static readonly Dictionary<string, (int Lo, int Hi)[]> ExpertExclude = new()
    {
        ["h"] = [(0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)],
    };

    internal static (int Lo, int Hi)[] ExpertRanges(string group, string tag) =>
        Experts.First(e => e.Group == group).Tags.First(t => t.Tag == tag).Ranges;

    internal static bool InRanges(int o, (int Lo, int Hi)[] rs)
    {
        foreach (var (a, b) in rs)
            if (a <= o && o <= b) return true;
        return false;
    }

    /// <summary><c>route._expert_of</c>: the expert tag whose scripts hold most of the text's letters, and that count.</summary>
    public static (string? Tag, int Count) ExpertOf(string text, IReadOnlyList<(string Tag, (int Lo, int Hi)[] Ranges)> table)
    {
        var n = new List<(string Tag, int N)>();
        foreach (Rune r in text.EnumerateRunes())
        {
            foreach (var (tag, rs) in table)
            {
                if (!InRanges(r.Value, rs)) continue;
                int i = n.FindIndex(e => e.Tag == tag);
                if (i < 0) n.Add((tag, 1));
                else n[i] = (tag, n[i].N + 1);
                break;
            }
        }

        if (n.Count == 0) return (null, 0);
        var best = n[0];
        foreach (var e in n)
            if (e.N > best.N) best = e;
        return best;
    }

    /// <summary><c>route.has_routing(models)</c>: the folder holds the router and the group models.</summary>
    public static bool HasRouting(string models, Onnx.ModelProvider provider)
    {
        bool Has(string g) => provider.ModelExists(Path.Combine(models, $"rec_{g}.onnx")) || provider.ModelExists(Path.Combine(models, $"rec_topk_{g}.onnx"));
        bool wOk = Has("W") || provider.ModelExists(Path.Combine(models, "router6.onnx"));
        return provider.ModelExists(Path.Combine(models, "router.onnx")) && File.Exists(Path.Combine(models, "meta_C.json"))
               && File.Exists(Path.Combine(models, "meta_W.json")) && Has("C") && wOk;
    }

    private static readonly Dictionary<char, char> Hg = new() { ['o'] = '0', ['O'] = '0', ['l'] = '1', ['I'] = '1' };

    /// <summary>
    /// <c>route._homoglyph</c>: in a token of digits with one o / O / l / I flanked by digits on both sides (>= 4
    /// characters, >= 3 digits), the letter is the digit ("2o19" -> "2019").
    /// </summary>
    public static string HomoglyphFix(string text)
    {
        // re.sub(r"\S+", fix, text): runs of code points that are not str.isspace()
        var sb = new StringBuilder(text.Length);
        int i = 0;
        while (i < text.Length)
        {
            int cp = char.ConvertToUtf32(text, i);
            int len = char.IsSurrogatePair(text, i) ? 2 : 1;
            if (PyUnicode.IsSpace(cp))
            {
                sb.Append(text, i, len);
                i += len;
                continue;
            }

            int j = i;
            while (j < text.Length)
            {
                int c2 = char.ConvertToUtf32(text, j);
                if (PyUnicode.IsSpace(c2)) break;
                j += char.IsSurrogatePair(text, j) ? 2 : 1;
            }

            sb.Append(FixToken(text[i..j]));
            i = j;
        }

        return sb.ToString();
    }

    private static string FixToken(string tok)
    {
        string core = PyText.Strip(tok, ".,;:()[]");
        if (core.Length < 4 || !core.All(c => c is >= '0' and <= '9' or 'o' or 'O' or 'l' or 'I') || core.Count(char.IsAsciiDigit) < 3)
            return tok;
        int idx = -1, n = 0;
        for (int i = 0; i < core.Length; i++)
            if (Hg.ContainsKey(core[i])) { idx = i; n++; }
        if (n != 1) return tok;
        if (!(0 < idx && idx < core.Length - 1 && char.IsAsciiDigit(core[idx - 1]) && char.IsAsciiDigit(core[idx + 1]))) return tok;
        string fixedCore = core[..idx] + Hg[core[idx]] + core[(idx + 1)..];
        int at = tok.IndexOf(core, StringComparison.Ordinal);
        return tok[..at] + fixedCore + tok[(at + core.Length)..];
    }

    private static readonly Regex NumTok = new(@"^[0-9][0-9.,:/%+\-]*$", RegexOptions.CultureInvariant);
    private static readonly HashSet<int> Bullets = [.. Py.CodePoints("●•○◦▪▫■□◆◇►▸‣⁃∙★☆➢➤✓✔")];
    private static readonly HashSet<int> Quotes = [.. Py.CodePoints("’‘“”′″")];

    private static bool InLex(string w, IReadOnlySet<string> vocab)
    {
        // every hyphen / slash part of 3+ letters in the lexicon (forty-two, and/or)
        var ps = Regex.Split(w, "[-/\u2010\u2013]", RegexOptions.CultureInvariant)
            .Select(q => Py.FromCodePoints(Py.CodePoints(q).Where(PyUnicode.IsAlpha)))
            .Where(q => q.Length > 0).ToList();
        return ps.Count > 0 && ps.Sum(PyText.Len) >= 3 && ps.All(q => PyText.Len(q) < 3 || vocab.Contains(PyText.Lower(q)));
    }

    private static bool Alpha3(string w) => PyText.Count(w, PyUnicode.IsAlpha) >= 3;

    private static List<int> Sym(string t) => PyText.SortedWhere(t, c =>
        c >= 0x80 && !PyUnicode.IsAlnum(c) && !PyUnicode.IsSpace(c) && !Quotes.Contains(c)
        && !(c is >= 0x3000 and <= 0x303F or >= 0xFF00 and <= 0xFFEF) && !Bullets.Contains(c));

    /// <summary>
    /// <c>route._lex_harm(lt, ht, vocab)</c>: harmful minus helpful word changes when H's reading replaces L's (words
    /// aligned by difflib). > 0: keep L's reading.
    /// </summary>
    public static int LexHarm(string lt, string ht, IReadOnlySet<string> vocab)
    {
        string[] lw = PyUnicode.Split(lt), hw = PyUnicode.Split(ht);
        List<int> sl = Sym(lt);
        if (HwSymKeep && sl.Count > 0 && !sl.SequenceEqual(Sym(ht))) return 1;
        int harm = 0, help = 0;
        foreach (var (op, i1, i2, j1, j2) in new SequenceMatcher(lw, hw).GetOpcodes())
        {
            if (op != "replace") continue;
            for (int q = 0; q < Math.Min(i2 - i1, j2 - j1); q++)
            {
                string a = lw[i1 + q], b = hw[j1 + q];
                int[] ac = Py.CodePoints(a), bc = Py.CodePoints(b);
                bool digitToAlpha = false;
                if (ac.Length == bc.Length)
                    for (int k = 0; k < ac.Length; k++)
                        if (PyUnicode.IsDigit(ac[k]) && PyUnicode.IsAlpha(bc[k])) { digitToAlpha = true; break; }
                if (NumTok.IsMatch(PyText.Strip(a, "()[],.;:")) && bc.Any(PyUnicode.IsAlpha)) harm++;
                else if (digitToAlpha) harm++;
                else if (b.Contains('?') && !a.Contains('?')) harm++;
                else if (InLex(a, vocab) && Alpha3(b) && !InLex(b, vocab)) harm++;
                else if (InLex(b, vocab) && Alpha3(a) && !InLex(a, vocab)) help++;
            }
        }

        return harm - help;
    }
}
