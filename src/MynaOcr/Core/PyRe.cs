namespace MynaOcr.Core;

/// <summary>
/// Python <c>re</c> character classes as .NET regex fragments. .NET's <c>\w</c> is [\p{L}\p{Mn}\p{Nd}\p{Pc}], Python's
/// is <c>str.isalnum()</c> plus '_' (letters and every numeric category, no marks): translate a Python pattern's
/// <c>\w</c> / <c>\W</c> / <c>[^\W\d_]</c> with these. <c>\d</c> (Nd) agrees. <c>\s</c> differs only on \x1c-\x1f.
/// </summary>
public static class PyRe
{
    /// <summary>Python <c>\w</c>.</summary>
    public const string W = @"[\p{L}\p{N}_]";
    /// <summary>Python <c>\W</c>.</summary>
    public const string NotW = @"[^\p{L}\p{N}_]";
    /// <summary>Python <c>[^\W\d_]</c>: letters and non-decimal numerics.</summary>
    public const string Letter = @"[\p{L}\p{Nl}\p{No}]";

    /// <summary>A code point that Python's <c>\w</c> matches.</summary>
    public static bool IsWord(int cp) => cp == '_' || PyUnicode.IsAlnum(cp);

    /// <summary>A code point that Python's <c>[^\W\d_]</c> matches.</summary>
    public static bool IsLetterClass(int cp) => cp != '_' && PyUnicode.IsAlnum(cp) && !PyUnicode.IsDecimal(cp);
}
