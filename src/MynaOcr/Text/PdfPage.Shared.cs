using System.Text.RegularExpressions;

namespace MynaOcr;

// Port of pdfpage.py, the part other areas use (the rest is in PdfPage.cs).
public static partial class PdfPage
{
    /// <summary><c>pdfpage._MATH_FONT</c>: font names of math fonts (searched, case-insensitive).</summary>
    public static readonly Regex MathFont = new(
        @"(cmmi|cmsy|cmex|msbm|msam|eufm|rsfs|eusm|math|txmi|txsy|txex|pxmi|pxsys?|pxex|" +
        @"rtxmi|ntxmi|newtxmi|newpxmi|stixtwomath|mi\d*$|sy\d*$|ex\d*$)",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.Compiled);
}
