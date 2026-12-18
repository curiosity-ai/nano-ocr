using System.Text;
using MynaOcr.Core;

namespace MynaOcr;

// Port of render.py, the part other areas use (the rest is in Render.cs).
public static partial class Render
{
    /// <summary>
    /// <c>render.VOCAB</c>: the L lexicon's lowercase word set for hyphen decisions at line breaks (set by the converter;
    /// process-wide, as in Python).
    /// </summary>
    public static IReadOnlySet<string>? Vocab { get; set; }

    /// <summary>
    /// <c>render._FIRST.match(b)</c> (<c>([^\W\d_]+)</c> anchored at the start): the leading run of letters, or null when
    /// <paramref name="b"/> does not start with one.
    /// </summary>
    public static string? MatchFirst(string b)
    {
        int i = 0;
        while (i < b.Length)
        {
            int cp = char.ConvertToUtf32(b, i);   // throws on a lone surrogate; Python strings cannot hold one either
            if (!PyRe.IsLetterClass(cp)) break;
            i += char.IsSurrogatePair(b, i) ? 2 : 1;
        }

        return i > 0 ? b[..i] : null;
    }

    /// <summary><c>render._LAST.search(a)</c> (<c>([^\W\d_]*)[-\u00ad]$</c>): the letters before a final hyphen, or null.</summary>
    internal static string? MatchLast(string a)
    {
        if (a.Length == 0 || a[^1] is not ('-' or '\u00ad')) return null;
        int end = a.Length - 1, i = end;
        while (i > 0)
        {
            int step = i >= 2 && char.IsSurrogatePair(a[i - 2], a[i - 1]) ? 2 : 1;
            int cp = step == 2 ? char.ConvertToUtf32(a[i - 2], a[i - 1]) : a[i - 1];
            if (!PyRe.IsLetterClass(cp)) break;
            i -= step;
        }

        return a[i..end];
    }

    /// <summary>
    /// <c>render.hyphen_join</c>: a line ending with a hyphen and the line after it. "keep" (a real hyphen), "drop" (a
    /// word broken at the line end), "weak" (both halves are words) or null (no evidence).
    /// </summary>
    public static string? HyphenJoin(string a, string b)
    {
        string? x = MatchLast(a), y = MatchFirst(b);
        if (x is null || y is null) return null;
        if (x.Length == 0 || CodePointLength(x) == 1 || (CodePointLength(x) > 1 && PyUnicode.IsUpper(x)) || IsUpperFirst(y))
            return "keep";
        if (Vocab is { Count: > 0 })
        {
            if (Vocab.Contains(PyLower(x + y))) return "drop";
            if (Vocab.Contains(PyLower(x)) && Vocab.Contains(PyLower(y))) return "weak";
        }

        return null;
    }

    private static int CodePointLength(string s)
    {
        int n = 0;
        foreach (Rune _ in s.EnumerateRunes()) n++;
        return n;
    }

    // y[:1].isupper(): the first code point alone
    private static bool IsUpperFirst(string y)
    {
        Rune r = Rune.GetRuneAt(y, 0);
        return PyUnicode.IsUpper(r.ToString());
    }

    /// <summary>Python's <c>str.lower()</c> for the lexicon (simple case mapping; Python's full mapping differs only for 'İ').</summary>
    public static string PyLower(string s) => s.ToLowerInvariant();
}
