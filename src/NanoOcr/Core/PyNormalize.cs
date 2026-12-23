using System.Buffers.Binary;
using System.Text;

namespace NanoOcr.Core;

/// <summary>
/// <c>unicodedata.normalize</c> from CPython's own tables (see gen_unicode.py). .NET's <c>string.Normalize</c> depends on
/// the host (ICU or NLS, each with its own Unicode version) and does nothing at all under invariant globalization, which
/// this library runs in; this gives Python's answer everywhere.
/// </summary>
#if PICO_OCR   // compiled into PicoOCR for the PDF text page
internal
#else
public
#endif
static class PyNormalize
{
    private static readonly Dictionary<int, (bool Compat, int[] Map)> Decomp = [];
    private static readonly Dictionary<long, int> Compose = [];

    private const int SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
    private const int LCount = 19, VCount = 21, TCount = 28, NCount = VCount * TCount, SCount = LCount * NCount;

    static PyNormalize()
    {
        using Stream s = typeof(PyNormalize).Assembly.GetManifestResourceStream("NanoOcr.pynorm.bin")
            ?? throw new InvalidOperationException("pynorm.bin resource missing");
        byte[] b = new byte[s.Length];
        s.ReadExactly(b);
        int p = 0;
        int U32() { int v = BinaryPrimitives.ReadInt32LittleEndian(b.AsSpan(p)); p += 4; return v; }
        int n = U32();
        for (int i = 0; i < n; i++)
        {
            int cp = U32();
            bool compat = b[p++] != 0;
            int[] map = new int[b[p++]];
            for (int k = 0; k < map.Length; k++) map[k] = U32();
            Decomp[cp] = (compat, map);
        }

        n = U32();
        for (int i = 0; i < n; i++)
        {
            int a = U32(), c = U32(), x = U32();
            Compose[Key(a, c)] = x;
        }
    }

    private static long Key(int a, int b) => ((long)a << 21) | (uint)b;

    /// <summary><c>unicodedata.normalize(form, s)</c> with form "NFC", "NFD", "NFKC" or "NFKD".</summary>
    public static string Normalize(string form, string s) => form switch
    {
        "NFC" => Nfc(s),
        "NFD" => Nfd(s),
        "NFKC" => Nfkc(s),
        "NFKD" => Nfkd(s),
        _ => throw new ArgumentException($"invalid normalization form {form}"),
    };

    public static string Nfd(string s) => Encode(Decompose(s, false));
    public static string Nfkd(string s) => Encode(Decompose(s, true));
    public static string Nfc(string s) => IsAsciiOnly(s) ? s : Encode(Recompose(Decompose(s, false)));
    public static string Nfkc(string s) => IsAsciiOnly(s) ? s : Encode(Recompose(Decompose(s, true)));

    private static bool IsAsciiOnly(string s) => Ascii.IsValid(s);

    private static List<int> Decompose(string s, bool compat)
    {
        var outp = new List<int>(s.Length);
        foreach (Rune r in s.EnumerateRunes()) Append(r.Value, compat, outp);
        // canonical ordering: a stable sort of each run of non-starters by combining class
        for (int i = 0; i < outp.Count; i++)
        {
            if (PyUnicode.Combining(outp[i]) == 0) continue;
            int j = i;
            while (j < outp.Count && PyUnicode.Combining(outp[j]) != 0) j++;
            if (j - i > 1)
            {
                int[] run = [.. outp.GetRange(i, j - i)];
                int[] sorted = [.. run.OrderBy(PyUnicode.Combining)];   // OrderBy is stable
                for (int k = 0; k < sorted.Length; k++) outp[i + k] = sorted[k];
            }

            i = j - 1;
        }

        return outp;
    }

    private static void Append(int cp, bool compat, List<int> outp)
    {
        if (cp is >= SBase and < SBase + SCount)
        {
            int si = cp - SBase;
            outp.Add(LBase + si / NCount);
            outp.Add(VBase + si % NCount / TCount);
            if (si % TCount != 0) outp.Add(TBase + si % TCount);
            return;
        }

        if (Decomp.TryGetValue(cp, out var d) && (compat || !d.Compat))
        {
            foreach (int x in d.Map) Append(x, compat, outp);
            return;
        }

        outp.Add(cp);
    }

    private static List<int> Recompose(List<int> d)
    {
        if (d.Count == 0) return d;
        var outp = new List<int>(d.Count);
        int starter = -1;   // index in outp of the last starter
        int lastCcc = -1;
        foreach (int c in d)
        {
            int ccc = PyUnicode.Combining(c);
            if (starter >= 0 && (lastCcc < ccc || (lastCcc == -1 && ccc == 0)) || (starter >= 0 && lastCcc == 0 && ccc == 0 && outp.Count - 1 == starter))
            {
                int s = outp[starter];
                int composed = ComposePair(s, c);
                if (composed >= 0 && (lastCcc < ccc || outp.Count - 1 == starter))
                {
                    outp[starter] = composed;
                    continue;
                }
            }

            if (ccc == 0)
            {
                starter = outp.Count;
                lastCcc = -1;
            }
            else
            {
                lastCcc = ccc;
            }

            outp.Add(c);
        }

        return outp;
    }

    private static int ComposePair(int a, int b)
    {
        if (a is >= LBase and < LBase + LCount && b is >= VBase and < VBase + VCount)
            return SBase + ((a - LBase) * VCount + (b - VBase)) * TCount;
        if (a is >= SBase and < SBase + SCount && (a - SBase) % TCount == 0 && b is > TBase and < TBase + TCount)
            return a + (b - TBase);
        return Compose.TryGetValue(Key(a, b), out int x) ? x : -1;
    }

    private static string Encode(List<int> cps)
    {
        var sb = new StringBuilder(cps.Count);
        foreach (int c in cps) sb.Append(char.ConvertFromUtf32(c));
        return sb.ToString();
    }
}
