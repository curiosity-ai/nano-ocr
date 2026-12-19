using System.Text;
using MynaOcr.Core;
using MynaOcr.Pipeline;

namespace MynaOcr;

/// <summary>Python <c>str</c> operations the recognition code needs, on code points.</summary>
internal static class PyText
{
    /// <summary><c>len(s)</c>: code points.</summary>
    public static int Len(string s)
    {
        int n = 0;
        for (int i = 0; i < s.Length; i++)
        {
            if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) i++;
            n++;
        }

        return n;
    }

    /// <summary>The code points of <paramref name="s"/>.</summary>
    public static int[] Cps(string s) => Py.CodePoints(s);

    /// <summary>One code point as a string.</summary>
    public static string Chr(int cp) => cp < 0x10000 ? ((char)cp).ToString() : char.ConvertFromUtf32(cp);

    /// <summary><c>ord(c)</c> of a one-character string, or -1 for an empty string.</summary>
    public static int Ord(string c) => c.Length == 0 ? -1 : char.ConvertToUtf32(c, 0);

    /// <summary>
    /// <c>str.lower()</c>: the full lowercase mapping (Unicode's simple mapping plus U+0130 -> "i̇", the one
    /// unconditional multi-character lowercase mapping) and CPython's Final_Sigma rule for U+03A3.
    /// </summary>
    public static string Lower(string s)
    {
        bool plain = true;
        foreach (char ch in s)
            if (ch >= 0x80 || (ch >= 'A' && ch <= 'Z')) { plain = false; break; }
        if (plain) return s;
        int[] cps = Cps(s);
        var sb = new StringBuilder(s.Length);
        for (int i = 0; i < cps.Length; i++)
        {
            int c = cps[i];
            if (c == 0x130) sb.Append("i\u0307");
            else if (c == 0x3A3) sb.Append(FinalSigma(cps, i) ? 'ς' : 'σ');
            else if (c < 0x80) sb.Append(c is >= 'A' and <= 'Z' ? (char)(c + 32) : (char)c);
            else if (NewerUpper.Contains(c)) sb.Append(char.ConvertFromUtf32(c));
            else if (Rune.IsValid(c)) sb.Append(Rune.ToLowerInvariant(new Rune(c)).ToString());
            else sb.Append((char)c);
        }

        return sb.ToString();
    }

    // characters cased in Unicode 16, which .NET's casing tables have and CPython 3.13's (Unicode 15.1) do not: Python
    // leaves them as they are (LowerMatchesPython compares every code point)
    private static readonly HashSet<int> NewerUpper = BuildNewerUpper();

    private static HashSet<int> BuildNewerUpper()
    {
        var d = new HashSet<int> { 0x1C89, 0xA7CB, 0xA7CC, 0xA7DA, 0xA7DC };
        for (int c = 0x10D50; c <= 0x10D65; c++) d.Add(c);
        return d;
    }

    // CPython's handle_capital_sigma: \p{cased}\p{case-ignorable}* Σ !(\p{case-ignorable}* \p{cased})
    private static bool FinalSigma(int[] cps, int i)
    {
        int j = i - 1, c = 0;
        for (; j >= 0; j--)
        {
            c = cps[j];
            if (!CaseIgnorable(c)) break;
        }

        bool fin = j >= 0 && Cased(c);
        if (fin && i + 1 < cps.Length)
        {
            for (j = i + 1; j < cps.Length; j++)
            {
                c = cps[j];
                if (!CaseIgnorable(c)) break;
            }

            fin = j == cps.Length || !Cased(c);
        }

        return fin;
    }

    private static bool Cased(int c) => PyUnicode.IsUpper(c) || PyUnicode.IsLower(c) || PyUnicode.IsTitle(c);

    private static bool CaseIgnorable(int c)
    {
        string cat = PyUnicode.Category(c);
        if (cat is "Mn" or "Me" or "Cf" or "Lm" or "Sk") return true;
        return c is '\'' or '.' or ':' or 0xB7 or 0x387 or 0x5F4 or 0x2018 or 0x2019 or 0x2024 or 0x2027 or 0xFE13 or 0xFE52
            or 0xFE55 or 0xFF07 or 0xFF0E or 0xFF1A;
    }

    /// <summary><c>s.strip(chars)</c>.</summary>
    public static string Strip(string s, string chars)
    {
        int a = 0, b = s.Length;
        while (a < b && chars.Contains(s[a])) a++;
        while (b > a && chars.Contains(s[b - 1])) b--;
        return s[a..b];
    }

    /// <summary><c>"".join(seq)</c>.</summary>
    public static string Join(IEnumerable<string> seq) => string.Concat(seq);

    /// <summary><c>sorted(c for c in t if pred(c))</c> as code points.</summary>
    public static List<int> SortedWhere(string t, Func<int, bool> pred)
    {
        var l = new List<int>();
        foreach (Rune r in t.EnumerateRunes())
            if (pred(r.Value)) l.Add(r.Value);
        l.Sort();
        return l;
    }

    /// <summary><c>any(pred(ch) for ch in t)</c>.</summary>
    public static bool Any(string t, Func<int, bool> pred)
    {
        foreach (Rune r in t.EnumerateRunes())
            if (pred(r.Value)) return true;
        return false;
    }

    /// <summary><c>sum(pred(ch) for ch in t)</c>.</summary>
    public static int Count(string t, Func<int, bool> pred)
    {
        int n = 0;
        foreach (Rune r in t.EnumerateRunes())
            if (pred(r.Value)) n++;
        return n;
    }

    /// <summary><c>c.isascii()</c> for one code point.</summary>
    public static bool IsAscii(int c) => c < 0x80;
}
