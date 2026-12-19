using System.Text;
using NanoOcr.Core;

namespace NanoOcr;

// Port of lexicon.py, the module-level helpers other areas use (the class itself is in Lexicon.cs).
public sealed partial class Lexicon
{
    /// <summary>
    /// <c>lexicon._cyrillic_greek</c>: set once a Latin lexicon holding Cyrillic / Greek words is loaded (process-wide, as
    /// in Python).
    /// </summary>
    internal static bool CyrillicGreek;

    /// <summary><c>lexicon._latin_letter</c>: letters the L recognizer reads.</summary>
    public static bool LatinLetter(int c) =>
        c == '\'' || (PyUnicode.IsAlpha(c) && (c < 0x250 || (CyrillicGreek && c is >= 0x370 and <= 0x52F)));

    private static readonly (int Lo, int Hi)[] WBlocks =
        [(0x0900, 0x0DFF), (0x0530, 0x058F), (0x10A0, 0x10FF), (0x1200, 0x137F), (0x0590, 0x05FF)];

    /// <summary><c>lexicon._w_letter</c>.</summary>
    public static bool WLetter(int c)
    {
        if (c is 0x200C or 0x200D) return true;
        foreach (var (lo, hi) in WBlocks)
            if (c >= lo && c <= hi)
                return PyUnicode.Category(c)[0] is 'L' or 'M';
        return false;
    }

    /// <summary><c>lexicon._words</c>: the runs of letters in text.</summary>
    public static List<string> Words(string text, Func<int, bool>? isLetter = null)
    {
        isLetter ??= LatinLetter;
        var outp = new List<string>();
        var w = new StringBuilder();
        foreach (Rune r in text.EnumerateRunes())
        {
            if (isLetter(r.Value))
            {
                w.Append(r.ToString());
            }
            else
            {
                if (w.Length > 0) outp.Add(w.ToString());
                w.Clear();
            }
        }

        if (w.Length > 0) outp.Add(w.ToString());
        return outp;
    }
}
