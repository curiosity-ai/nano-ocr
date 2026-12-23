using System.Buffers.Binary;
using System.Text;

namespace NanoOcr.Core;

/// <summary>
/// CPython's Unicode database (the version <c>tools/reference/gen_unicode.py</c> ran under, 15.1.0), so that
/// <c>str.isalpha()</c>, <c>unicodedata.category()</c>, <c>unicodedata.bidirectional()</c> and the rest give exactly
/// what the Python pipeline sees. .NET ships a different Unicode version and has no bidi-class API.
/// All lookups are by code point; strings are walked by code point (Python indexes strings that way).
/// </summary>
#if PICO_OCR   // compiled into PicoOCR for the PDF text page
internal
#else
public
#endif
static class PyUnicode
{
    [Flags]
    private enum F : ushort
    {
        Alpha = 1, Digit = 2, Decimal = 4, Numeric = 8, Space = 16, Upper = 32, Lower = 64, Title = 128,
        Printable = 256, BrahmicName = 512, LatinName = 1024, GreekCyrillicName = 2048,
    }

    private static readonly string[] Cats;
    private static readonly string[] Bidis;
    private static readonly int[] Starts;
    private static readonly byte[] CatOf, BidiOf, CccOf;
    private static readonly ushort[] FlagsOf;

    /// <summary>The Unicode version of the table (CPython's <c>unicodedata.unidata_version</c>).</summary>
    public static string Version { get; }

    static PyUnicode()
    {
        using Stream s = typeof(PyUnicode).Assembly.GetManifestResourceStream("NanoOcr.pyunicode.bin")
            ?? throw new InvalidOperationException("pyunicode.bin resource missing");
        byte[] b = new byte[s.Length];
        s.ReadExactly(b);
        int p = 4;
        string Str()
        {
            int n = b[p++];
            string r = Encoding.ASCII.GetString(b, p, n);
            p += n;
            return r;
        }

        Version = Str();
        Cats = new string[b[p++]];
        for (int i = 0; i < Cats.Length; i++) Cats[i] = Str();
        Bidis = new string[b[p++]];
        for (int i = 0; i < Bidis.Length; i++) Bidis[i] = Str();
        int runs = BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(p));
        p += 4;
        Starts = new int[runs];
        CatOf = new byte[runs];
        BidiOf = new byte[runs];
        CccOf = new byte[runs];
        FlagsOf = new ushort[runs];
        for (int i = 0; i < runs; i++, p += 9)
        {
            Starts[i] = BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(p));
            CatOf[i] = b[p + 4];
            BidiOf[i] = b[p + 5];
            CccOf[i] = b[p + 6];
            FlagsOf[i] = BinaryPrimitives.ReadUInt16LittleEndian(b.AsSpan(p + 7));
        }
    }

    private static int Run(int cp)
    {
        if ((uint)cp > 0x10FFFF) cp = 0x10FFFF;   // not a code point: treat like an unassigned one
        int i = Array.BinarySearch(Starts, cp);
        return i >= 0 ? i : ~i - 1;
    }

    private static bool Has(int cp, F f) => ((F)FlagsOf[Run(cp)] & f) != 0;

    /// <summary><c>unicodedata.category(c)</c>, e.g. "Lu".</summary>
    public static string Category(int cp) => Cats[CatOf[Run(cp)]];

    /// <summary><c>unicodedata.bidirectional(c)</c>, e.g. "AL"; "" for unassigned code points.</summary>
    public static string Bidirectional(int cp) => Bidis[BidiOf[Run(cp)]];

    /// <summary><c>unicodedata.combining(c)</c>: the canonical combining class.</summary>
    public static int Combining(int cp) => CccOf[Run(cp)];

    public static bool IsAlpha(int cp) => Has(cp, F.Alpha);
    public static bool IsDigit(int cp) => Has(cp, F.Digit);
    public static bool IsDecimal(int cp) => Has(cp, F.Decimal);
    public static bool IsNumeric(int cp) => Has(cp, F.Numeric);
    public static bool IsAlnum(int cp) => Has(cp, F.Alpha | F.Decimal | F.Digit | F.Numeric);
    public static bool IsSpace(int cp) => Has(cp, F.Space);
    public static bool IsUpper(int cp) => Has(cp, F.Upper);
    public static bool IsLower(int cp) => Has(cp, F.Lower);
    public static bool IsTitle(int cp) => Has(cp, F.Title);
    public static bool IsPrintable(int cp) => Has(cp, F.Printable);

    /// <summary><c>unicodedata.name(c, "").startswith(textlines._BRAHMIC)</c>.</summary>
    public static bool HasBrahmicName(int cp) => Has(cp, F.BrahmicName);

    /// <summary><c>"LATIN" in unicodedata.name(c, "")</c>.</summary>
    public static bool HasLatinName(int cp) => Has(cp, F.LatinName);

    /// <summary><c>"GREEK" in name or "CYRILLIC" in name</c>.</summary>
    public static bool HasGreekOrCyrillicName(int cp) => Has(cp, F.GreekCyrillicName);

    // ------------------------------------------------------------------ str methods (by code point)

    private static bool All(string s, Func<int, bool> p)
    {
        if (s.Length == 0) return false;
        foreach (Rune r in s.EnumerateRunes())
            if (!p(r.Value)) return false;
        return true;
    }

    /// <summary><c>s.isalpha()</c>.</summary>
    public static bool IsAlpha(string s) => All(s, IsAlpha);
    /// <summary><c>s.isdigit()</c>.</summary>
    public static bool IsDigit(string s) => All(s, IsDigit);
    /// <summary><c>s.isdecimal()</c>.</summary>
    public static bool IsDecimal(string s) => All(s, IsDecimal);
    /// <summary><c>s.isnumeric()</c>.</summary>
    public static bool IsNumeric(string s) => All(s, IsNumeric);
    /// <summary><c>s.isalnum()</c>.</summary>
    public static bool IsAlnum(string s) => All(s, IsAlnum);
    /// <summary><c>s.isspace()</c>.</summary>
    public static bool IsSpace(string s) => All(s, IsSpace);
    /// <summary><c>s.isascii()</c> (true for the empty string, as in Python).</summary>
    public static bool IsAscii(string s) => Ascii.IsValid(s);

    /// <summary><c>s.isupper()</c>: at least one cased character and no lower-case or title-case one.</summary>
    public static bool IsUpper(string s)
    {
        bool cased = false;
        foreach (Rune r in s.EnumerateRunes())
        {
            if (IsLower(r.Value) || IsTitle(r.Value)) return false;
            if (IsUpper(r.Value)) cased = true;
        }

        return cased;
    }

    /// <summary><c>s.islower()</c>.</summary>
    public static bool IsLower(string s)
    {
        bool cased = false;
        foreach (Rune r in s.EnumerateRunes())
        {
            if (IsUpper(r.Value) || IsTitle(r.Value)) return false;
            if (IsLower(r.Value)) cased = true;
        }

        return cased;
    }

    /// <summary>Python's <c>s.strip()</c> with no argument (whitespace as <c>str.isspace</c> defines it).</summary>
    public static string Strip(string s) => s.Trim(IsSpaceChar);

    /// <summary>Python's <c>s.split()</c> with no argument: runs of whitespace separate, no empty items.</summary>
    public static string[] Split(string s)
    {
        var parts = new List<string>();
        int i = 0;
        while (i < s.Length)
        {
            while (i < s.Length && IsSpaceChar(s[i])) i++;
            int j = i;
            while (j < s.Length && !IsSpaceChar(s[j])) j++;
            if (j > i) parts.Add(s[i..j]);
            i = j;
        }

        return [.. parts];
    }

    // Every Python whitespace character is in the BMP, so a UTF-16 unit test is exact.
    private static bool IsSpaceChar(char c) => !char.IsSurrogate(c) && IsSpace(c);

    private static string Trim(this string s, Func<char, bool> p)
    {
        int a = 0, b = s.Length;
        while (a < b && p(s[a])) a++;
        while (b > a && p(s[b - 1])) b--;
        return s[a..b];
    }
}
