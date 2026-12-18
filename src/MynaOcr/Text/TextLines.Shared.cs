using System.Text;
using MynaOcr.Core;

namespace MynaOcr;

// Port of textlines.py, the part other areas use (the rest is in TextLines.cs).
public static partial class TextLines
{
    /// <summary><c>textlines.rtl_share</c>: share of the letters in text that are right to left (Hebrew, Arabic).</summary>
    public static double RtlShare(string text)
    {
        if (PyUnicode.IsAscii(text)) return 0.0;
        int letters = 0, rtl = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            if (!PyUnicode.IsAlpha(r.Value)) continue;
            letters++;
            string b = PyUnicode.Bidirectional(r.Value);
            if (b is "R" or "AL") rtl++;
        }

        return letters == 0 ? 0.0 : (double)rtl / letters;
    }
}
