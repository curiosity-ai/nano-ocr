using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;
using NanoOcr.Pipeline;

namespace NanoOcr;

// Port of textlines.py (the shared part is in TextLines.Shared.cs): lines from a PDF text layer, characters -> words ->
// text lines -> segments. The native helpers tlwords.c / tlclust.c are speed-ups of the Python loops ported here.
//
// Numerics follow numpy 2 (NEP 50): boxes are float32 and a Python float meeting a float32 value is narrowed to float32,
// in arithmetic and in comparisons; Python's min / max return their first argument on ties.
public static partial class TextLines
{
    /// <summary><c>WORD_GAP</c>: x font size, a forward gap this wide ends a word.</summary>
    public const double WordGap = 0.3;
    /// <summary><c>LINE_OVERLAP</c>.</summary>
    public const double LineOverlap = 0.5;
    /// <summary><c>SEG_GAP</c>.</summary>
    public const double SegGap = 0.75;
    /// <summary><c>TALL</c>.</summary>
    public const double Tall = 2.0;
    /// <summary><c>TALL_JOIN</c>.</summary>
    public const double TallJoin = 1.5;
    /// <summary><c>INDIC_SPACE</c>.</summary>
    public const double IndicSpace = 0.12;
    /// <summary><c>DUP_OVERLAP</c> (DUP_WORDS on).</summary>
    public const double DupOverlap = 0.5;
    /// <summary><c>TL_SPLIT_DY</c> (TL_SPLIT on).</summary>
    public const double TlSplitDy = 0.4;
    // MARKJOIN is off by default: not ported.

    /// <summary><c>_MATHFONT_RE</c>: math fonts whose control-character glyph codes stay in their word.</summary>
    private static readonly Regex MathFontRe = new(@"(cmex|cmsy|cmmi|msam|msbm|txex|pxex|txsy|pxsy|math|ex\d*$|sy\d*$)",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.Compiled);

    /// <summary><c>textlines.Word</c>.</summary>
    public sealed class Word
    {
        public required string Text { get; set; }
        /// <summary>Tight (ink) box, page pixels [4].</summary>
        public required float[] Box { get; set; }
        /// <summary>Font box, page pixels [4].</summary>
        public required float[] Loose { get; set; }
        /// <summary>Font size, pixels (a float32 value).</summary>
        public double Size { get; set; }
        /// <summary>Share of characters with weight &gt;= 600.</summary>
        public double Bold { get; set; }
        public int Quarter { get; set; }
        /// <summary>Indices into <see cref="Chars"/>.</summary>
        public required List<int> Chars { get; set; }
    }

    /// <summary><c>textlines.Segment</c>.</summary>
    public sealed class Segment
    {
        public required string Text { get; set; }
        /// <summary>Union of the words' tight boxes.</summary>
        public required float[] Box { get; set; }
        /// <summary>Union of loose boxes.</summary>
        public required float[] Loose { get; set; }
        /// <summary>Median font size of its words.</summary>
        public double Size { get; set; }
        public double Bold { get; set; }
        public int Quarter { get; set; }
        public required List<Word> Words { get; set; }
        /// <summary>Index of its text line (segments of one line share it).</summary>
        public int Line { get; set; } = -1;
    }

    private static int FirstCp(string s) => char.IsHighSurrogate(s[0]) && s.Length > 1 && char.IsLowSurrogate(s[1])
        ? char.ConvertToUtf32(s[0], s[1]) : s[0];

    /// <summary><c>textlines._math_glyph</c>: character i is in a math font (narrow list).</summary>
    internal static bool MathGlyph(Chars ch, int i) => ch.Font.Count > 0 && MathFontRe.IsMatch(ch.Font[i] ?? "");

    /// <summary><c>textlines._to_frame</c>: a page-pixel box in the frame where text of quarter q runs left to right.</summary>
    public static float[] ToFrame(float[] b, int q) => q switch
    {
        0 => (float[])b.Clone(),
        1 => [b[1], -b[2], b[3], -b[0]],
        2 => [-b[2], -b[3], -b[0], -b[1]],
        3 => [-b[3], b[0], -b[1], b[2]],
        _ => throw new ArgumentOutOfRangeException(nameof(q)),
    };

    /// <summary><c>textlines._from_frame</c>.</summary>
    public static float[] FromFrame(float[] b, int q) => q switch
    {
        0 => (float[])b.Clone(),
        1 => [-b[3], b[0], -b[1], b[2]],
        2 => [-b[2], -b[3], -b[0], -b[1]],
        3 => [b[1], -b[2], b[3], -b[0]],
        _ => throw new ArgumentOutOfRangeException(nameof(q)),
    };

    /// <summary><c>textlines._is_rtl</c>.</summary>
    public static bool IsRtl(string c) => c.Length > 0 && PyUnicode.Bidirectional(FirstCp(c)) is "R" or "AL";

    /// <summary><c>textlines._is_brahmic</c>: the character's Unicode name starts with a Brahmic script's.</summary>
    public static bool IsBrahmic(string c) => c.Length > 0 && PyUnicode.HasBrahmicName(FirstCp(c));

    private static bool IsMark(string c) => c.Length > 0 && PyUnicode.Category(FirstCp(c))[0] == 'M';

    // Python `c in "\r\n"`: substring test (the empty string is in every string)
    private static bool InCrLf(string c) => c.Length == 0 || c is "\r" or "\n" or "\r\n";

    private static bool IsSpace(string c) => PyUnicode.IsSpace(c);

    /// <summary><c>textlines._false_space</c>: character i is a space between two Indic letters drawn almost touching.</summary>
    internal static bool FalseSpace(Chars ch, int i, bool[] keep)
    {
        int n = ch.Count;
        if (!IsSpace(ch.Text[i])) return false;
        var a = new List<int>(4);
        for (int k = i - 1; k > Math.Max(-1, i - 5) && a.Count < 4; k--)
            if (keep[k] && !IsSpace(ch.Text[k])) a.Add(k);
        var b = new List<int>(4);
        for (int k = i + 1; k < Math.Min(n, i + 5) && b.Count < 4; k++)
            if (keep[k] && !IsSpace(ch.Text[k])) b.Add(k);
        if (a.Count == 0 || b.Count == 0 || !(IsBrahmic(ch.Text[a[0]]) && IsBrahmic(ch.Text[b[0]]))) return false;
        for (int k = a[0] + 1; k < b[0]; k++)
            if (ch.Text[k] is var t && (t.Length == 0 || t == "\r" || t == "\n" || t == "\r\n")) return false;
        if (ch.Quarter[a[0]] != 0 || ch.Quarter[b[0]] != 0) return false;
        if (ch.InkSp is { } ink && ink.Contains(i)) return true;
        if (IsMark(ch.Text[b[0]])) return true;
        double x1 = double.NegativeInfinity, x0 = double.PositiveInfinity;
        bool first = true;
        foreach (int k in a)
        {
            double v = ch.Tight[k][2];
            if (first || v > x1) x1 = v;
            first = false;
        }

        first = true;
        foreach (int k in b)
        {
            double v = ch.Tight[k][0];
            if (first || v < x0) x0 = v;
            first = false;
        }

        double size = Math.Max(ch.Size[a[0]], 1e-3);
        return x0 - x1 < IndicSpace * size;
    }

    /// <summary><c>textlines._med32</c>: <c>float(np.median(float32 values))</c> for v sorted.</summary>
    internal static double Med32(List<double> v)
    {
        int n = v.Count;
        if (n % 2 == 1) return v[n / 2];
        return ((float)v[n / 2 - 1] + (float)v[n / 2]) / 2f;
    }

    private static float NpMin(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Min(a, b);
    private static float NpMax(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Max(a, b);
    // Python min / max: the first argument unless the second is strictly smaller / larger
    private static float PyMin(float a, float b) => b < a ? b : a;
    private static float PyMax(float a, float b) => b > a ? b : a;

    /// <summary><c>textlines._words_from</c>: Word objects for (text, quarter, char ids): per word the min / max of its
    /// characters' boxes, the median of their sizes (float32) and the share of bold characters.</summary>
    private static List<Word> WordsFrom(Chars ch, List<(string Text, int Q, List<int> C)> pend)
    {
        var out_ = new List<Word>(pend.Count);
        foreach ((string t, int q, List<int> c) in pend)
        {
            float[] box = [float.PositiveInfinity, float.PositiveInfinity, float.NegativeInfinity, float.NegativeInfinity];
            float[] loose = [float.PositiveInfinity, float.PositiveInfinity, float.NegativeInfinity, float.NegativeInfinity];
            var sz = new float[c.Count];
            int bold = 0;
            for (int k = 0; k < c.Count; k++)
            {
                float[] tb = ch.Tight[c[k]], lb = ch.Loose[c[k]];
                if (k == 0)
                {
                    tb.CopyTo(box, 0);
                    lb.CopyTo(loose, 0);
                }
                else
                {
                    box[0] = NpMin(box[0], tb[0]); box[1] = NpMin(box[1], tb[1]);
                    box[2] = NpMax(box[2], tb[2]); box[3] = NpMax(box[3], tb[3]);
                    loose[0] = NpMin(loose[0], lb[0]); loose[1] = NpMin(loose[1], lb[1]);
                    loose[2] = NpMax(loose[2], lb[2]); loose[3] = NpMax(loose[3], lb[3]);
                }

                sz[k] = ch.Size[c[k]];
                if (ch.Weight[c[k]] >= 600) bold++;
            }

            Array.Sort(sz, NumpyFloatOrder);   // np.lexsort: NaN last
            int n = c.Count, mid = n / 2;
            float med = n % 2 == 1 ? sz[mid] : (sz[Math.Max(mid - 1, 0)] + sz[mid]) / 2f;
            out_.Add(new Word
            {
                Text = t, Box = box, Loose = loose, Size = med, Bold = (double)bold / n, Quarter = q, Chars = c,
            });
        }

        return out_;
    }

    private static readonly Comparison<float> NumpyFloatOrder = (x, y) =>
        float.IsNaN(x) ? (float.IsNaN(y) ? 0 : 1) : float.IsNaN(y) ? -1 : x.CompareTo(y);

    /// <summary><c>textlines._dedup</c>: a word drawn twice (same text and quarter, boxes overlapping at least
    /// DUP_OVERLAP of the smaller) keeps its first copy.</summary>
    private static List<Word> Dedup(List<Word> ws)
    {
        if (ws.Count < 2) return ws;
        var seen = new Dictionary<(string, int), List<float[]>>();
        var out_ = new List<Word>(ws.Count);
        foreach (Word w in ws)
        {
            string t = PyUnicode.Strip(w.Text);
            if (t.Length == 0)
            {
                out_.Add(w);
                continue;
            }

            float[] b = w.Box;
            bool dup = false;
            if (seen.TryGetValue((t, w.Quarter), out List<float[]>? prev))
            {
                foreach (float[] c in prev)
                {
                    float iw = PyMin(b[2], c[2]) - PyMax(b[0], c[0]), ih = PyMin(b[3], c[3]) - PyMax(b[1], c[1]);
                    if (iw > 0 && ih > 0)
                    {
                        float a = PyMin((b[2] - b[0]) * (b[3] - b[1]), (c[2] - c[0]) * (c[3] - c[1]));
                        if (a > 0 && iw * ih >= (float)DupOverlap * a)
                        {
                            dup = true;
                            break;
                        }
                    }
                }
            }

            if (dup) continue;
            if (prev is null) seen[(t, w.Quarter)] = prev = [];
            prev.Add(b);
            out_.Add(w);
        }

        return out_;
    }

    /// <summary>
    /// <c>textlines.words</c> (the pure-Python <c>_words_py</c>; the native loop gives the same words): words in content
    /// order. <paramref name="keep"/>: the characters to use (default: the visible ones).
    /// </summary>
    public static List<Word> Words(Chars ch, bool[]? keep = null)
    {
        int n = ch.Count;
        if (keep is null)
        {
            keep = new bool[n];
            for (int i = 0; i < n; i++) keep[i] = !ch.Invisible[i];
        }

        var cur = new List<int>();
        var pend = new List<(string, int, List<int>)>();
        var frames = new Dictionary<int, float[][]>();
        bool glue = false;

        float[] Fb(int i, int q)
        {
            if (!frames.TryGetValue(q, out float[][]? f))
            {
                f = new float[n][];
                for (int k = 0; k < n; k++) f[k] = ToFrame(ch.Loose[k], q);
                frames[q] = f;
            }

            return f[i];
        }

        void Flush()
        {
            if (cur.Count == 0) return;
            FlushWord(ch, [.. cur], Fb, pend);
            cur.Clear();
        }

        for (int i = 0; i < n; i++)
        {
            string c = ch.Text[i];
            if (ch.Absorbed is { } ab && ab.Contains(i)) continue;
            if (IsSpace(c) && FalseSpace(ch, i, keep))
            {
                glue = cur.Count > 0;
                continue;
            }

            if (!keep[i] || InCrLf(c) || IsSpace(c)
                || (PyUnicode.Category(FirstCp(c)) is "Cc" or "Cf" && c != "\u00ad" && c != "\x00" && !MathGlyph(ch, i)))
            {
                Flush();
                continue;
            }

            int q = ch.Quarter[i];
            if (q < 0)
            {
                Flush();
                continue;
            }

            if (cur.Count > 0)
            {
                int j = cur[^1];
                if (ch.Quarter[j] != q)
                {
                    Flush();
                }
                else
                {
                    float[] a = Fb(j, q), b = Fb(i, q);
                    float hm = PyMin(a[3] - a[1], b[3] - b[1]);
                    // h = max(hm, 1e-3): the float32 hm, or the Python float 1e-3 (then LINE_OVERLAP * h is a Python float,
                    // narrowed to float32 to meet the float32 overlap)
                    float lim = 1e-3 > hm ? (float)(LineOverlap * 1e-3) : (float)LineOverlap * hm;
                    float ov = PyMin(a[3], b[3]) - PyMax(a[1], b[1]);
                    double size = ch.Size[i];
                    if (ch.Size[j] > size) size = ch.Size[j];
                    if (1e-3 > size) size = 1e-3;
                    float gap;
                    bool back;
                    if (IsRtl(ch.Text[j]) || IsRtl(c))
                    {
                        gap = a[0] - b[2];
                        back = b[0] > a[2];
                    }
                    else
                    {
                        gap = b[0] - a[2];
                        back = b[2] < a[0];
                    }

                    if (back && IsBrahmic(c) && IsBrahmic(ch.Text[j]) && (IsMark(c) || IsMark(ch.Text[j])))
                        back = false;
                    if (glue && ov >= lim)
                    {
                    }
                    else if (ov < lim || gap > (float)(WordGap * size) || back)
                    {
                        Flush();
                    }
                }
            }

            glue = false;
            cur.Add(i);
        }

        Flush();
        return Dedup(WordsFrom(ch, pend));
    }

    /// <summary><c>textlines._flush_word</c>: one word's characters (ascending index) -> (text, quarter, char ids).</summary>
    private static void FlushWord(Chars ch, List<int> cur, Func<int, int, float[]> fb, List<(string, int, List<int>)> pend)
    {
        int q = ch.Quarter[cur[0]];
        bool rtl = false;
        foreach (int i in cur)
            if (IsRtl(ch.Text[i])) { rtl = true; break; }
        if (rtl)
        {
            // right to left by position; a combining mark goes with the letter before it
            var keys = new (double Base, int N)[cur.Count];
            double? bas = null;
            for (int k = 0; k < cur.Count; k++)
            {
                int i = cur[k];
                if (bas is null || !IsMark(ch.Text[i]))
                {
                    float[] f = fb(i, q);
                    bas = -(double)(f[0] + f[2]);
                }

                keys[k] = (bas.Value, k);
            }

            int[] idx = Enumerable.Range(0, cur.Count).OrderBy(k => keys[k].Base).ThenBy(k => keys[k].N).ToArray();
            cur = [.. idx.Select(k => cur[k])];
        }

        var sb = new StringBuilder();
        bool control = false;
        foreach (int i in cur)
        {
            sb.Append(ch.Text[i]);
            if (ch.Text[i].Length > 0 && FirstCp(ch.Text[i]) < 32) control = true;
        }

        string text = sb.ToString();
        if (control)
        {
            sb.Clear();
            foreach (int i in cur)
            {
                string t = ch.Text[i];
                if (!(t.Length > 0 && FirstCp(t) < 32 && t != "\x00")) sb.Append(t);
            }

            text = sb.ToString();
        }

        pend.Add((text, q, cur));
    }

    // Python sorted / argsort(kind="stable") over float32 keys (NaN last)
    private static List<int> StableSortBy(IEnumerable<int> ids, Func<int, float> key)
    {
        var list = ids.ToList();
        var keys = list.Select(key).ToArray();
        int[] order = Enumerable.Range(0, list.Count).OrderBy(k => keys[k], Comparer<float>.Create(NumpyFloatOrder)).ToArray();
        return [.. order.Select(k => list[k])];
    }

    private static float MedianF(IEnumerable<float> v)
    {
        float[] a = v.ToArray();
        return FastNp.Median(a);
    }

    /// <summary><c>textlines._split_interleaved</c>: a line whose words fall into two interleaved baseline clusters is
    /// split into the two.</summary>
    private static List<List<int>> SplitInterleaved(List<int> li, float[][] fl, List<Word> group)
    {
        if (li.Count < 4) return [li];
        List<int> ids = StableSortBy(li, i => (fl[i][1] + fl[i][3]) / 2);
        var yc = ids.Select(i => (fl[i][1] + fl[i][3]) / 2).ToArray();
        double h = MedianF(ids.Select(i => fl[i][3] - fl[i][1]));
        var gaps = new float[yc.Length - 1];
        for (int t = 0; t < gaps.Length; t++) gaps[t] = yc[t + 1] - yc[t];
        int k = Py.ArgMax(gaps);
        if (gaps[k] <= (float)(TlSplitDy * h) || k + 1 < 2 || ids.Count - k - 1 < 2) return [li];
        List<int> a = ids[..(k + 1)], b = ids[(k + 1)..];
        foreach (int i in a.Concat(b))
            if (group[i].Text.Length == 0) return [li];
        string txt = string.Concat(li.Select(i => group[i].Text));
        int letters = 0, latin = 0;
        foreach (Rune r in txt.EnumerateRunes())
        {
            int c = r.Value;
            if ("=+−±×÷∑∫√∞≤≥≈^_{}".Contains(r.ToString(), StringComparison.Ordinal) || c is >= 0x370 and <= 0x3FF) return [li];
            if (PyUnicode.IsAlpha(c))
            {
                letters++;
                if (c < 128 || c is >= 0x3400 and <= 0x9FFF || c is >= 0xC0 and <= 0x24F) latin++;
            }
        }

        if (letters > 0 && latin < 0.8 * letters) return [li];
        double ha = MedianF(a.Select(i => fl[i][3] - fl[i][1])), hb = MedianF(b.Select(i => fl[i][3] - fl[i][1]));
        double ratio = ha / Math.Max(hb, 1e-3);
        if (!(0.6 <= ratio && ratio <= 1.6)) return [li];
        float ax0 = PyMinAll(a.Select(i => fl[i][0])), ax1 = PyMaxAll(a.Select(i => fl[i][2]));
        float bx0 = PyMinAll(b.Select(i => fl[i][0])), bx1 = PyMaxAll(b.Select(i => fl[i][2]));
        float ov = PyMin(ax1, bx1) - PyMax(ax0, bx0);
        if (ov <= 0.5f * PyMin(ax1 - ax0, bx1 - bx0)) return [li];
        return [.. SplitInterleaved(a, fl, group), .. SplitInterleaved(b, fl, group)];
    }

    private static float PyMinAll(IEnumerable<float> v)
    {
        bool first = true;
        float m = 0;
        foreach (float x in v)
        {
            if (first || x < m) m = x;
            first = false;
        }

        return m;
    }

    private static float PyMaxAll(IEnumerable<float> v)
    {
        bool first = true;
        float m = 0;
        foreach (float x in v)
        {
            if (first || x > m) m = x;
            first = false;
        }

        return m;
    }

    // bisect.insort (insort_right): after equal values
    private static void Insort(List<double> a, double x)
    {
        int lo = 0, hi = a.Count;
        while (lo < hi)
        {
            int mid = (lo + hi) / 2;
            if (x < a[mid]) hi = mid;
            else lo = mid + 1;
        }

        a.Insert(lo, x);
    }

    /// <summary><c>textlines.segments</c>: words -> text lines (per direction) -> segments, in no particular order.</summary>
    public static List<Segment> Segments(List<Word> ws)
    {
        var out_ = new List<Segment>();
        int lineId = 0;
        foreach (int q in ws.Select(w => w.Quarter).Distinct().Order())
        {
            List<Word> group = ws.Where(w => w.Quarter == q).ToList();
            bool anyEmpty = group.Any(w => w.Text.Length == 0);
            var fl = new float[group.Count][];
            for (int i = 0; i < group.Count; i++)
                fl[i] = ToFrame(anyEmpty && group[i].Text.Length == 0 ? group[i].Box : group[i].Loose, q);
            int nW = group.Count;
            List<int> order = StableSortBy(Enumerable.Range(0, nW), i => (fl[i][1] + fl[i][3]) / 2);
            var hs = new float[nW];
            for (int i = 0; i < nW; i++) hs[i] = fl[i][3] - fl[i][1];
            float tallLim = (float)(Tall * FastNp.Median(hs));
            var tall = new bool[nW];
            for (int i = 0; i < nW; i++) tall[i] = hs[i] > tallLim && group[i].Text.Length > 0;
            var lines = new List<List<int>>();
            var fy0 = new double[nW];
            var fy1 = new double[nW];
            var fh = new double[nW];
            for (int i = 0; i < nW; i++)
            {
                fy0[i] = fl[i][1];
                fy1[i] = fl[i][3];
                fh[i] = fl[i][3] - fl[i][1];
            }

            var srt = new List<(List<double> A0, List<double> A1, List<double> Ah)>();
            var B0 = new double[nW];
            var B1 = new double[nW];
            var BH = new double[nW];
            var LT = new bool[nW];
            int nl = 0;
            foreach (int i in order)
            {
                double y0 = fy0[i], y1 = fy1[i];
                double h = Math.Max(y1 - y0, 1e-3);
                int lo = Math.Max(0, nl - 39);
                int best = -1;
                double bestV = double.NegativeInfinity;
                bool ti = tall[i];
                for (int L = nl - 1; L >= lo; L--)
                {
                    double bh = BH[L];
                    double mn = Math.Min(h, bh);
                    double ok = Math.Min(y1, B1[L]) - Math.Max(y0, B0[L]);
                    bool lt = LT[L];
                    bool skip = (ti | lt) && !(ti && lt && Math.Max(h, bh) <= TallJoin * mn);
                    bool good = !skip && ok >= LineOverlap * mn && ok > 0.0;
                    if (good && ok > bestV)
                    {
                        bestV = ok;
                        best = L;
                    }
                }

                if (best < 0)
                {
                    lines.Add([i]);
                    B0[nl] = y0;
                    B1[nl] = y1;
                    BH[nl] = h;
                    LT[nl] = tall[i];
                    srt.Add(([fy0[i]], [fy1[i]], [fh[i]]));
                    nl++;
                }
                else
                {
                    lines[best].Add(i);
                    (List<double> a0, List<double> a1, List<double> ah) = srt[best];
                    Insort(a0, fy0[i]);
                    Insort(a1, fy1[i]);
                    Insort(ah, fh[i]);
                    B0[best] = Med32(a0);
                    B1[best] = Med32(a1);
                    BH[best] = Med32(ah);
                }
            }

            lines = [.. lines.SelectMany(li => SplitInterleaved(li, fl, group))];
            foreach (List<int> li0 in lines)
            {
                List<int> li = StableSortBy(li0, i => fl[i][0]);
                double lh = MedianF(li.Select(i => fl[i][3] - fl[i][1]));
                bool rtl = RtlShare(string.Join(" ", li.Select(i => group[i].Text))) > 0.5;
                var parts = new List<List<int>>();
                var cur = new List<int> { li[0] };
                float right = fl[li[0]][2];
                float segLim = (float)(SegGap * lh);
                foreach (int i in li.Skip(1))
                {
                    if (fl[i][0] - right > segLim)
                    {
                        parts.Add(cur);
                        cur = [];
                    }

                    cur.Add(i);
                    right = PyMax(right, fl[i][2]);
                }

                parts.Add(cur);
                foreach (List<int> part in parts)
                {
                    List<Word> wl = part.Select(i => group[i]).ToList();
                    if (rtl) wl.Reverse();
                    float[] box = Union(wl.Select(w => w.Box)), loose = Union(wl.Select(w => w.Loose));
                    double[] sizes = wl.Select(w => w.Size).ToArray();
                    double[] bolds = wl.Select(w => w.Bold).ToArray();
                    out_.Add(new Segment
                    {
                        Text = string.Join(" ", wl.Where(w => w.Text.Length > 0).Select(w => w.Text)),
                        Box = box, Loose = loose, Size = FastNp.Median(sizes), Bold = PyDouble.Mean(bolds), Quarter = q, Words = wl,
                        Line = lineId,
                    });
                }

                lineId++;
            }
        }

        return out_;
    }

    // np.array(boxes)[:, k].min() / .max() (NaN propagates)
    private static float[] Union(IEnumerable<float[]> boxes)
    {
        float[]? u = null;
        foreach (float[] b in boxes)
        {
            if (u is null)
            {
                u = (float[])b.Clone();
                continue;
            }

            u[0] = NpMin(u[0], b[0]);
            u[1] = NpMin(u[1], b[1]);
            u[2] = NpMax(u[2], b[2]);
            u[3] = NpMax(u[3], b[3]);
        }

        return u ?? throw new ArgumentException("union of no boxes");
    }
}
