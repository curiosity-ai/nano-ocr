using System.Text;
using NanoOcr.Core;

namespace NanoOcr;

/// <summary>
/// The numpy / Python idioms the layout area's ports share: float32 element functions, numpy's medians and means of
/// Python float lists, zlib's crc32 and code-point string helpers. Not a port of one module.
/// </summary>
internal static class Np
{
    /// <summary><c>np.log1p</c> of a float32 value (evaluated in double, rounded once).</summary>
    public static float Log1p(float x) => (float)Math.Log(1.0 + (double)x);

    /// <summary><c>np.log1p</c> of a float64 value.</summary>
    public static double Log1p(double x) => Math.Abs(x) < 1e-4 ? x - x * x / 2 + x * x * x / 3 : Math.Log(1.0 + x);

    /// <summary><c>np.sign(v) * np.log1p(np.abs(v))</c> in float32.</summary>
    public static float SignedLog(float v) => v > 0 ? Log1p(v) : v < 0 ? -Log1p(-v) : 0f;

    /// <summary><c>np.sign(v) * np.log1p(np.abs(v))</c> in float64.</summary>
    public static double SignedLog(double v) => v > 0 ? Log1p(v) : v < 0 ? -Log1p(-v) : 0.0;

    /// <summary><c>1.0 / (1.0 + np.exp(-x))</c> on a float32 array element (float32 operations).</summary>
    public static float Sigmoid(float x)
    {
        float e = MathF.Exp(-x);
        float d = 1f + e;
        return 1f / d;
    }

    /// <summary><c>float(np.median(list_of_python_floats))</c>: the float64 median.</summary>
    public static double Median(IReadOnlyList<double> v)
    {
        double[] a = [.. v];
        return FastNp.Median(a);
    }

    /// <summary><c>float(np.median(float32 array))</c>.</summary>
    public static float Median(IReadOnlyList<float> v)
    {
        float[] a = [.. v];
        return FastNp.Median(a);
    }

    /// <summary><c>np.mean</c> of a list of Python floats (numpy's pairwise float64 sum).</summary>
    public static double Mean(IReadOnlyList<double> v)
    {
        double[] a = [.. v];
        return NanoOcr.Pipeline.PyDouble.Mean(a);
    }

    /// <summary>Python's <c>len(s)</c>: code points.</summary>
    public static int Len(string s)
    {
        int n = 0;
        for (int i = 0; i < s.Length; i++)
            if (!char.IsLowSurrogate(s[i]) || i == 0 || !char.IsHighSurrogate(s[i - 1])) n++;
        return n;
    }

    /// <summary>Python's <c>s[:n]</c> (code points).</summary>
    public static string Prefix(string s, int n)
    {
        int i = 0, k = 0;
        while (i < s.Length && k < n)
        {
            i += char.IsSurrogatePair(s, i) ? 2 : 1;
            k++;
        }

        return s[..i];
    }

    /// <summary>The code points of s.</summary>
    public static IEnumerable<int> Cps(string s)
    {
        foreach (Rune r in s.EnumerateRunes()) yield return r.Value;
    }

    /// <summary>Python's <c>s[-2]</c> (code point), or -1.</summary>
    public static int CpFromEnd(string s, int k)
    {
        int[] c = Pipeline.Py.CodePoints(s);
        return c.Length >= k ? c[^k] : -1;
    }

    /// <summary><c>zlib.crc32(data)</c>.</summary>
    public static uint Crc32(ReadOnlySpan<byte> data)
    {
        uint c = 0xFFFFFFFFu;
        foreach (byte b in data) c = CrcTable[(c ^ b) & 0xFF] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
    }

    private static readonly uint[] CrcTable = MakeCrc();

    private static uint[] MakeCrc()
    {
        var t = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[n] = c;
        }

        return t;
    }

    /// <summary>A stable sort of indices by a key (Python's <c>sorted(ids, key=...)</c>).</summary>
    public static List<int> SortedBy<TKey>(IEnumerable<int> ids, Func<int, TKey> key) => [.. ids.OrderBy(key)];

    /// <summary>Python <c>html.unescape</c> for text this package escaped (<c>html.escape(quote=False)</c>): one pass over
    /// <c>&amp;amp;</c>, <c>&amp;lt;</c>, <c>&amp;gt;</c>, <c>&amp;quot;</c> and <c>&amp;#39;</c>.</summary>
    public static string HtmlUnescape(string s)
    {
        if (!s.Contains('&')) return s;
        var sb = new StringBuilder(s.Length);
        for (int i = 0; i < s.Length; i++)
        {
            if (s[i] == '&')
            {
                string? hit = null;
                foreach (var (e, v) in Entities)
                    if (string.CompareOrdinal(s, i, e, 0, e.Length) == 0) { hit = e; sb.Append(v); break; }
                if (hit is not null) { i += hit.Length - 1; continue; }
            }

            sb.Append(s[i]);
        }

        return sb.ToString();
    }

    private static readonly (string, string)[] Entities = [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&#39;", "'"), ("&#x27;", "'")];

    /// <summary>Python's <c>\b</c> (word boundary on Python's <c>\w</c>) as a .NET regex fragment.</summary>
    public const string B = "(?:(?<=" + PyRe.W + ")(?!" + PyRe.W + ")|(?<!" + PyRe.W + ")(?=" + PyRe.W + "))";
}
