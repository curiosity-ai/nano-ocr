using NanoOcr.Core;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>
/// Port of <c>labels.py</c>, the reading-side conventions: recognizer classes (Hangul jamo, RTL visual order, Indic
/// visual order) back to text. The training-side functions (<c>label_norm</c>, <c>to_classes</c>, <c>from_classes</c>)
/// are not used when reading and are not ported. Sequences are Python's lists of one-character strings.
/// </summary>
public static class Labels
{
    // Lao / Thai niggahita -> AM, and the AA / AM that may follow it
    private static readonly Dictionary<string, string> Niggahita = new() { ["\u0ECD"] = "\u0EB3", ["\u0E4D"] = "\u0E33" };
    private static readonly Dictionary<string, (string, string)> Aa = new()
    {
        ["\u0ECD"] = ("\u0EB2", "\u0EB3"), ["\u0E4D"] = ("\u0E32", "\u0E33"),
    };

    private static readonly HashSet<string> ToneMarks = ["\u0EC8", "\u0EC9", "\u0ECA", "\u0ECB", "\u0E48", "\u0E49", "\u0E4A", "\u0E4B"];

    /// <summary><c>labels.PRE_BASE</c>: vowel signs drawn left of their consonant cluster.</summary>
    public static readonly HashSet<string> PreBase = Set("िॎিেৈਿિେெேைെേൈෙෛေេែៃ");

    /// <summary><c>labels.SPLIT</c>: two-part vowels and their canonical decompositions.</summary>
    public static readonly Dictionary<string, string> Split =
        Py.CodePoints("োୈୋொோൊോො").Select(PyText.Chr).ToDictionary(c => c, PyNormalize.Nfd);

    private static readonly HashSet<string> Virama = Set("्্੍્୍்్್്්္်្");
    private static readonly HashSet<string> Nukta = Set("़়਼઼଼಼");
    private static readonly HashSet<string> Joiner = ["\u200C", "\u200D"];

    private static HashSet<string> Set(string chars) => [.. Py.CodePoints(chars).Select(PyText.Chr)];

    /// <summary><c>labels._am</c>: niggahita followed (tone marks between allowed) by AA or AM -> AM, at the mean x.</summary>
    private static (List<string>, List<double>) Am(List<string> seq, List<double> pos)
    {
        var oc = new List<string>();
        var ox = new List<double>();
        int i = 0;
        while (i < seq.Count)
        {
            string c = seq[i];
            if (Niggahita.TryGetValue(c, out string? am))
            {
                int j = i + 1;
                while (j < seq.Count && ToneMarks.Contains(seq[j])) j++;
                var (aa, am2) = Aa[c];
                if (j < seq.Count && (seq[j] == aa || seq[j] == am2))
                {
                    oc.AddRange(seq.GetRange(i + 1, j - i - 1));
                    ox.AddRange(pos.GetRange(i + 1, j - i - 1));
                    oc.Add(am);
                    ox.Add((pos[i] + pos[j]) / 2);
                    i = j + 1;
                    continue;
                }
            }

            oc.Add(c);
            ox.Add(pos[i]);
            i++;
        }

        return (oc, ox);
    }

    private static bool IsJamo(string c) => PyText.Ord(c) is >= 0x1100 and <= 0x11FF;

    private static string BidiOfFirst(string c) => PyUnicode.Bidirectional(c.Length == 0 ? ' ' : char.ConvertToUtf32(c, 0));

    /// <summary>
    /// <c>labels.from_classes_aligned</c>: Hangul jamo recombined (a syllable at the mean x of its jamo); a line with
    /// RTL letters reordered from visual to logical order by runs. -> (text, xs) in logical order.
    /// </summary>
    public static (string Text, List<double> Xs) FromClassesAligned(IReadOnlyList<string> chars, IReadOnlyList<double> xs)
    {
        var seq = chars.ToList();
        var pos = xs.ToList();
        if (seq.Any(Niggahita.ContainsKey)) (seq, pos) = Am(seq, pos);
        if (seq.Any(IsJamo))
        {
            var oc = new List<string>();
            var ox = new List<double>();
            int i = 0;
            while (i < seq.Count)
            {
                int j = i + 1;
                while (j < seq.Count && IsJamo(seq[j]) && IsJamo(seq[i]))
                {
                    if (PyText.Len(PyNormalize.Nfc(string.Concat(seq.GetRange(i, j + 1 - i)))) != 1) break;
                    j++;
                }

                oc.Add(PyNormalize.Nfc(string.Concat(seq.GetRange(i, j - i))));
                double s = 0;
                for (int k = i; k < j; k++) s += pos[k];
                ox.Add(s / (j - i));
                i = j;
            }

            (seq, pos) = (oc, ox);
        }

        if (!seq.Any(c => BidiOfFirst(c) is "R" or "AL")) return (string.Concat(seq), pos);
        int n = seq.Count;
        var kind = new char[n];
        for (int i = 0; i < n; i++)
        {
            string b = BidiOfFirst(seq[i]);
            kind[i] = b is "R" or "AL" ? 'R' : b is "L" or "EN" or "AN" ? 'L' : 'N';
        }

        for (int i = 0; i < n; i++)
        {
            if (kind[i] != 'N') continue;
            char l = 'R', r = 'R';
            for (int j = i - 1; j >= 0; j--) if (kind[j] != 'N') { l = kind[j]; break; }
            for (int j = i + 1; j < n; j++) if (kind[j] != 'N') { r = kind[j]; break; }
            kind[i] = l == 'L' && r == 'L' ? 'L' : 'R';
        }

        var runs = new List<(char Kind, int From, int To)>();
        for (int i = 0; i < n;)
        {
            int j = i;
            while (j < n && kind[j] == kind[i]) j++;
            runs.Add((kind[i], i, j));
            i = j;
        }

        var order = new List<int>(n);
        for (int ri = runs.Count - 1; ri >= 0; ri--)
        {
            var (k, a, b) = runs[ri];
            if (k == 'R') for (int i = b - 1; i >= a; i--) order.Add(i);
            else for (int i = a; i < b; i++) order.Add(i);
        }

        return (string.Concat(order.Select(i => seq[i])), [.. order.Select(i => pos[i])]);
    }

    /// <summary><c>labels._base</c>: a consonant (or independent letter) of a Brahmic-like script.</summary>
    private static bool IsBase(string c)
    {
        if (PyText.Len(c) != 1) return false;
        int o = PyText.Ord(c);
        return PyUnicode.Category(o) == "Lo" && o is >= 0x0900 and <= 0x17FF;
    }

    /// <summary><c>labels.to_visual</c>: each pre-base vowel sign moved before its consonant cluster.</summary>
    public static string ToVisual(string s)
    {
        var cps = Py.CodePoints(s).Select(PyText.Chr).ToList();
        if (!cps.Any(c => PreBase.Contains(c) || Split.ContainsKey(c))) return s;
        var t = Py.CodePoints(string.Concat(cps.Select(c => Split.GetValueOrDefault(c, c)))).Select(PyText.Chr).ToList();
        int i = 0;
        while (i < t.Count)
        {
            if (PreBase.Contains(t[i]) && i > 0)
            {
                int j = i - 1;
                while (j > 0 && Nukta.Contains(t[j])) j--;
                if (IsBase(t[j]))
                {
                    while (true)
                    {
                        int k = j - 1;
                        while (k > 0 && Joiner.Contains(t[k])) k--;
                        if (k > 0 && Virama.Contains(t[k]))
                        {
                            int m = k - 1;
                            while (m > 0 && Nukta.Contains(t[m])) m--;
                            if (IsBase(t[m]))
                            {
                                j = m;
                                continue;
                            }
                        }

                        break;
                    }

                    string c = t[i];
                    t.RemoveAt(i);
                    t.Insert(j, c);
                }
            }

            i++;
        }

        return string.Concat(t);
    }

    /// <summary><c>labels._cluster_end</c>.</summary>
    private static int ClusterEnd(List<string> t, int j)
    {
        int k = j + 1;
        while (k < t.Count && Nukta.Contains(t[k])) k++;
        while (true)
        {
            int m = k;
            if (m < t.Count && Virama.Contains(t[m]))
            {
                m++;
                while (m < t.Count && Joiner.Contains(t[m])) m++;
                if (m < t.Count && IsBase(t[m]))
                {
                    k = m + 1;
                    while (k < t.Count && Nukta.Contains(t[k])) k++;
                    continue;
                }
            }

            return k;
        }
    }

    /// <summary>
    /// <c>labels.to_logical(chars, xs)</c>: visual -> logical, pre-base vowel signs after their cluster, split vowels
    /// recombined. Returns the inputs themselves when there is nothing to move (as Python does).
    /// </summary>
    public static (List<string> Chars, List<double> Xs) ToLogical(List<string> chars, List<double> xs)
    {
        if (!chars.Any(PreBase.Contains)) return (chars, xs);
        var t = new List<string>(chars);
        var p = new List<double>(xs);
        int i = 0;
        while (i < t.Count)
        {
            if (PreBase.Contains(t[i]) && i + 1 < t.Count && IsBase(t[i + 1]))
            {
                int e = ClusterEnd(t, i + 1);
                string c = t[i];
                double x = p[i];
                t.RemoveAt(i);
                p.RemoveAt(i);
                t.Insert(e - 1, c);
                p.Insert(e - 1, x);
                i = e;
                continue;
            }

            i++;
        }

        var oc = new List<string>();
        var ox = new List<double>();
        i = 0;
        while (i < t.Count)
        {
            if (i + 1 < t.Count && PyText.Len(PyNormalize.Nfc(t[i] + t[i + 1])) == 1 && PreBase.Contains(t[i]))
            {
                oc.Add(PyNormalize.Nfc(t[i] + t[i + 1]));
                ox.Add((p[i] + p[i + 1]) / 2);
                i += 2;
            }
            else
            {
                oc.Add(t[i]);
                ox.Add(p[i]);
                i++;
            }
        }

        return (oc, ox);
    }
}
