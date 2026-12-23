using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;
using NanoOcr.Pipeline;
using NanoOcr.Imaging;

namespace NanoOcr;

/// <summary>
/// The pure text-layer helpers of <c>pipeline.py</c> (they operate on <see cref="Chars"/> and text-layer segments only),
/// named after the Python functions. Defaults of the switches they sit behind (LAYER_FIX, PUA_MAP, LIG_FIX,
/// UPSIDE_CHECK) are on; the caller decides whether to call them, as <c>page_from_pdf</c> does.
/// </summary>
public static class LayerFixes
{
    /// <summary><c>MIN_LAYER_CHARS</c>.</summary>
    public const int MinLayerChars = 30;
    /// <summary><c>TURN_SHARE</c>.</summary>
    public const double TurnShare = 0.8;
    /// <summary><c>SIDE_SHARE</c>.</summary>
    public const double SideShare = 0.15;
    /// <summary><c>SIDE_MIN_CHARS</c>.</summary>
    public const int SideMinChars = 150;
    /// <summary><c>LIG_GAP</c>.</summary>
    public const double LigGap = 0.25;
    /// <summary><c>INK_SPACE</c> (MYNA_INKSP default).</summary>
    public const double InkSpace = 0.15;
    /// <summary><c>INK_B0, INK_B1</c>.</summary>
    public const double InkB0 = 0.15, InkB1 = 0.8;
    /// <summary><c>HR</c>.</summary>
    public const double Hr = 0.85;

    private static readonly string[] Ligs = ["ff", "fi", "fl", "ffi", "ffl", "ft", "st"];
    private static readonly Dictionary<string, string> LigChar = new()
    {
        ["ff"] = "\ufb00", ["fi"] = "\ufb01", ["fl"] = "\ufb02", ["ffi"] = "\ufb03", ["ffl"] = "\ufb04", ["ft"] = "\ufb05", ["st"] = "\ufb06",
    };
    private static readonly Dictionary<string, string> LigT1 = new()
    {
        ["\x1b"] = "ff", ["\x1c"] = "fi", ["\x1d"] = "fl", ["\x1e"] = "ffi", ["\x1f"] = "ffl",
    };
    private static readonly Dictionary<string, string> SpacingAccent = new()
    {
        ["\u00b4"] = "\u0301", ["\u00a8"] = "\u0308", ["\u02c6"] = "\u0302", ["\u02dc"] = "\u0303", ["\u00b8"] = "\u0327",
        ["\u02da"] = "\u030a", ["\u02c7"] = "\u030c", ["\u02d8"] = "\u0306", ["\u00af"] = "\u0304", ["\u02d9"] = "\u0307",
    };
    /// <summary><c>_CMEX_WS</c>: CMEX big delimiters at codes the text layer returns as whitespace.</summary>
    private static readonly Dictionary<string, string> CmexWs = new()
    {
        ["\t"] = "}", ["\n"] = "\u27e8", ["\x0b"] = "\u27e9", ["\x0c"] = "|", ["\r"] = "\u2016", ["\x1c"] = "\u27e8",
        ["\x1d"] = "\u27e9", ["\x1e"] = "/", ["\x1f"] = "\\", [" "] = "(",
    };
    /// <summary><c>_SYMBOL_ENC</c>: Adobe Symbol encoding.</summary>
    private static readonly Dictionary<int, string> SymbolEnc = new()
    {
        [0x20] = " ", [0x21] = "!", [0x22] = "\u2200", [0x23] = "#", [0x24] = "\u2203", [0x25] = "%", [0x26] = "&", [0x27] = "\u220b",
        [0x28] = "(", [0x29] = ")", [0x2A] = "\u2217", [0x2B] = "+", [0x2C] = ",", [0x2D] = "\u2212", [0x2E] = ".", [0x2F] = "/",
        [0x30] = "0", [0x31] = "1", [0x32] = "2", [0x33] = "3", [0x34] = "4", [0x35] = "5", [0x36] = "6", [0x37] = "7",
        [0x38] = "8", [0x39] = "9", [0x3A] = ":", [0x3B] = ";", [0x3C] = "<", [0x3D] = "=", [0x3E] = ">", [0x3F] = "?",
        [0x40] = "\u2245", [0x41] = "\u0391", [0x42] = "\u0392", [0x43] = "\u03a7", [0x44] = "\u0394", [0x45] = "\u0395", [0x46] = "\u03a6", [0x47] = "\u0393",
        [0x48] = "\u0397", [0x49] = "\u0399", [0x4A] = "\u03d1", [0x4B] = "\u039a", [0x4C] = "\u039b", [0x4D] = "\u039c", [0x4E] = "\u039d", [0x4F] = "\u039f",
        [0x50] = "\u03a0", [0x51] = "\u0398", [0x52] = "\u03a1", [0x53] = "\u03a3", [0x54] = "\u03a4", [0x55] = "\u03a5", [0x56] = "\u03c2", [0x57] = "\u03a9",
        [0x58] = "\u039e", [0x59] = "\u03a8", [0x5A] = "\u0396", [0x5B] = "[", [0x5C] = "\u2234", [0x5D] = "]", [0x5E] = "\u22a5", [0x5F] = "_",
        [0x60] = "\u203e", [0x61] = "\u03b1", [0x62] = "\u03b2", [0x63] = "\u03c7", [0x64] = "\u03b4", [0x65] = "\u03b5", [0x66] = "\u03c6", [0x67] = "\u03b3",
        [0x68] = "\u03b7", [0x69] = "\u03b9", [0x6A] = "\u03d5", [0x6B] = "\u03ba", [0x6C] = "\u03bb", [0x6D] = "\u03bc", [0x6E] = "\u03bd", [0x6F] = "\u03bf",
        [0x70] = "\u03c0", [0x71] = "\u03b8", [0x72] = "\u03c1", [0x73] = "\u03c3", [0x74] = "\u03c4", [0x75] = "\u03c5", [0x76] = "\u03d6", [0x77] = "\u03c9",
        [0x78] = "\u03be", [0x79] = "\u03c8", [0x7A] = "\u03b6", [0x7B] = "{", [0x7C] = "|", [0x7D] = "}", [0x7E] = "\u223c", [0xA0] = "\u20ac",
        [0xA1] = "\u03d2", [0xA2] = "\u2032", [0xA3] = "\u2264", [0xA4] = "\u2044", [0xA5] = "\u221e", [0xA6] = "\u0192", [0xA7] = "\u2663", [0xA8] = "\u2666",
        [0xA9] = "\u2665", [0xAA] = "\u2660", [0xAB] = "\u2194", [0xAC] = "\u2190", [0xAD] = "\u2191", [0xAE] = "\u2192", [0xAF] = "\u2193", [0xB0] = "\u00b0",
        [0xB1] = "\u00b1", [0xB2] = "\u2033", [0xB3] = "\u2265", [0xB4] = "\u00d7", [0xB5] = "\u221d", [0xB6] = "\u2202", [0xB7] = "\u2022", [0xB8] = "\u00f7",
        [0xB9] = "\u2260", [0xBA] = "\u2261", [0xBB] = "\u2248", [0xBC] = "\u2026", [0xBD] = "\u23d0", [0xBE] = "\u23af", [0xBF] = "\u21b5", [0xC0] = "\u2135",
        [0xC1] = "\u2111", [0xC2] = "\u211c", [0xC3] = "\u2118", [0xC4] = "\u2297", [0xC5] = "\u2295", [0xC6] = "\u2205", [0xC7] = "\u2229", [0xC8] = "\u222a",
        [0xC9] = "\u2283", [0xCA] = "\u2287", [0xCB] = "\u2284", [0xCC] = "\u2282", [0xCD] = "\u2286", [0xCE] = "\u2208", [0xCF] = "\u2209", [0xD0] = "\u2220",
        [0xD1] = "\u2207", [0xD2] = "\u00ae", [0xD3] = "\u00a9", [0xD4] = "\u2122", [0xD5] = "\u220f", [0xD6] = "\u221a", [0xD7] = "\u22c5", [0xD8] = "\u00ac",
        [0xD9] = "\u2227", [0xDA] = "\u2228", [0xDB] = "\u21d4", [0xDC] = "\u21d0", [0xDD] = "\u21d1", [0xDE] = "\u21d2", [0xDF] = "\u21d3", [0xE0] = "\u25ca",
        [0xE1] = "\u2329", [0xE2] = "\u00ae", [0xE3] = "\u00a9", [0xE4] = "\u2122", [0xE5] = "\u2211", [0xE6] = "\u239b", [0xE7] = "\u239c", [0xE8] = "\u239d",
        [0xE9] = "\u23a1", [0xEA] = "\u23a2", [0xEB] = "\u23a3", [0xEC] = "\u23a7", [0xED] = "\u23a8", [0xEE] = "\u23a9", [0xEF] = "\u23aa", [0xF1] = "\u232a",
        [0xF2] = "\u222b", [0xF3] = "\u2320", [0xF4] = "\u23ae", [0xF5] = "\u2321", [0xF6] = "\u239e", [0xF7] = "\u239f", [0xF8] = "\u23a0", [0xF9] = "\u23a4",
        [0xFA] = "\u23a5", [0xFB] = "\u23a6", [0xFC] = "\u23ab", [0xFD] = "\u23ac", [0xFE] = "\u23ad",    };
    private static readonly Dictionary<int, string> Wingdings = new()
    {
        [0x6C] = "\u25cf", [0x6E] = "\u25a0", [0x6F] = "\u25a1", [0x71] = "\u2751", [0x75] = "\u25c6", [0x76] = "\u2756",
        [0xA7] = "\u25aa", [0xA8] = "\u25fb", [0xD8] = "\u27a2", [0xFB] = "\u2717", [0xFC] = "\u2713", [0xFD] = "\u2612",
        [0xFE] = "\u2611",
    };
    private const RegexOptions Ci = RegexOptions.IgnoreCase | RegexOptions.CultureInvariant;
    private static readonly Regex SymbolFont = new("^symbol", Ci);
    private static readonly Regex DingbatFont = new("wingding|webding|dingbat|fontawesome|marlett", Ci);
    private static readonly Regex Wingdings1 = new("wingdings(?![23])", Ci);
    /// <summary><c>_WD2</c>.</summary>
    private static readonly Regex Wd2 = new(@"wingdings\s*-?\s*2", Ci);
    /// <summary><c>_CX</c>: Indic, Thai / Lao, Myanmar, Khmer.</summary>
    private static readonly Regex Cx = new("[\u0900-\u0dff\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff]", RegexOptions.CultureInvariant);
    /// <summary><c>_VIR</c>: viramas.</summary>
    private static readonly Regex Vir = new("[\u094d\u09cd\u0a4d\u0acd\u0b4d\u0bcd\u0c4d\u0ccd\u0d4d\u0dca\u1039\u103a\u17d2\u0e3a]", RegexOptions.CultureInvariant);
    private static readonly HashSet<string> LigPunct = ["!", "\"", "#", "$", "%", "&"];

    private static int Cp(string s) => char.IsHighSurrogate(s[0]) && s.Length > 1 ? char.ConvertToUtf32(s[0], s[1]) : s[0];
    private static int Len(string s) => Py.CodePoints(s).Length;
    private static bool IsAlpha(string s) => PyUnicode.IsAlpha(s);
    private static bool InVocab(string w) => Render.Vocab is { } v && v.Contains(Render.PyLower(w));
    private static bool HasVocab => Render.Vocab is { Count: > 0 };
    private static double PyMax(double a, double b) => b > a ? b : a;
    private static double PyMin(double a, double b) => b < a ? b : a;
    private static float PyMinF(float a, float b) => b < a ? b : a;
    private static float PyMaxF(float a, float b) => b > a ? b : a;

    /// <summary><c>pipeline._in_word</c>: the letter has a same-font, similar-size letter neighbour.</summary>
    public static bool InWord(Chars ch, int j)
    {
        foreach (int k in (ReadOnlySpan<int>)[j - 1, j + 1])
        {
            if (0 <= k && k < ch.Count && ch.Text[k].Length > 0 && IsAlpha(ch.Text[k]) && (ch.Font.Count == 0 || ch.Font[k] == ch.Font[j])
                && Math.Abs((double)ch.Size[k] - ch.Size[j]) <= 0.15 * PyMax(ch.Size[j], 1.0))
                return true;
        }

        return false;
    }

    /// <summary><c>pipeline._text_nbr</c>: a ligature control code inside text (a non-math letter neighbour in its font).</summary>
    public static bool TextNbr(Chars ch, int i)
    {
        foreach (int j in (ReadOnlySpan<int>)[i - 1, i + 1])
        {
            if (0 <= j && j < ch.Count && ch.Text[j].Length > 0 && IsAlpha(ch.Text[j]) && !TextLines.MathGlyph(ch, j)
                && (ch.Font.Count == 0 || ch.Font[j] == ch.Font[i]))
                return true;
        }

        return false;
    }

    /// <summary>
    /// <c>pipeline._layer_glyph_fixes</c>: TeX ligature control codes 0x1B-0x1F become the ligature that makes a lexicon
    /// word (else the T1 table's); a spacing accent drawn over a letter is composed into it (NFC) and absorbed.
    /// </summary>
    public static void LayerGlyphFixes(Chars ch)
    {
        int n = ch.Count;
        if (n == 0) return;
        List<string> txt = ch.Text;
        for (int i = 0; i < n; i++)
        {
            string c = txt[i];
            if (LigT1.TryGetValue(c, out string? t1) && !TextLines.MathGlyph(ch, i) && TextNbr(ch, i))
            {
                int a = i - 1;
                while (a >= 0 && txt[a].Length > 0 && IsAlpha(txt[a])) a--;
                int b = i + 1;
                while (b < n && txt[b].Length > 0 && (IsAlpha(txt[b]) || LigT1.ContainsKey(txt[b]))) b++;
                string left = string.Concat(txt.Skip(a + 1).Take(i - a - 1));
                string right = string.Concat(txt.Skip(i + 1).Take(b - i - 1).Select(t => LigT1.GetValueOrDefault(t, t)));
                string pick = t1;
                if (HasVocab && (left.Length > 0 || right.Length > 0))
                {
                    List<string> ok = Ligs.Where(g => InVocab(left + g + right)).ToList();
                    if (ok.Count > 0) pick = ok.Contains(pick) ? pick : ok[0];
                }

                txt[i] = LigChar[pick];
            }
            else if (SpacingAccent.TryGetValue(c, out string? comb) && !TextLines.MathGlyph(ch, i))
            {
                double cx = ((double)ch.Tight[i][0] + ch.Tight[i][2]) / 2;
                double ay = ((double)ch.Tight[i][1] + ch.Tight[i][3]) / 2;
                int best = -1;
                for (int j = Math.Max(0, i - 40); j < Math.Min(n, i + 41); j++)
                {
                    if (j == i || txt[j].Length == 0 || Len(txt[j]) != 1 || !IsAlpha(txt[j]) || ch.Invisible[j] || ch.Quarter[j] != ch.Quarter[i])
                        continue;
                    if (TextLines.MathGlyph(ch, j) || (ch.Font.Count > 0 && ch.Font[j] != ch.Font[i])) continue;
                    if (!InWord(ch, j)) continue;
                    double x0 = ch.Tight[j][0], y0 = ch.Tight[j][1], x1 = ch.Tight[j][2], y1 = ch.Tight[j][3];
                    double h = PyMax(y1 - y0, 1.0);
                    if (x0 - 1 <= cx && cx <= x1 + 1 && y0 - 1.2 * h <= ay && ay <= y1 + 0.6 * h)
                    {
                        if (best < 0 || Math.Abs(j - i) < Math.Abs(best - i)) best = j;
                    }
                }

                if (best >= 0)
                {
                    string compd = PyNormalize.Nfc(txt[best] + comb);
                    if (Len(compd) == 1)
                    {
                        txt[best] = compd;
                        ch.Invisible[i] = true;
                        (ch.Absorbed ??= []).Add(i);
                    }
                }
            }
        }
    }

    /// <summary><c>pipeline._pua_symbols</c>: private-use glyphs of Symbol / dingbat fonts -> their characters.</summary>
    public static void PuaSymbols(Chars ch)
    {
        List<string> fnt = ch.Font;
        if (fnt.Count == 0) return;
        List<string> txt = ch.Text;
        int n = txt.Count;
        for (int i = 0; i < n; i++)
        {
            string c = txt[i];
            if (c.Length == 0 || Len(c) != 1 || Cp(c) is < 0xF020 or > 0xF0FF) continue;
            string f = fnt[i] ?? "";
            int code = Cp(c) - 0xF000;
            string? nw;
            if (SymbolFont.IsMatch(f))
            {
                nw = SymbolEnc.GetValueOrDefault(code);
            }
            else if (DingbatFont.IsMatch(f))
            {
                nw = Wingdings1.IsMatch(f) ? Wingdings.GetValueOrDefault(code) : null;
                if (nw is null)
                {
                    int k = i - 1;
                    while (k >= 0 && txt[k].Length == 0) k--;
                    bool start = k < 0 || PyUnicode.IsSpace(txt[k]) || txt[k] is "\n" or "\r" or "\n\r"
                                 || Math.Abs((double)ch.Tight[k][1] - ch.Tight[i][1]) > 0.6 * PyMax(ch.Size[i], 1.0);
                    nw = start ? "\u2022" : null;
                }
            }
            else
            {
                continue;
            }

            if (!string.IsNullOrEmpty(nw)) txt[i] = nw;
        }
    }

    /// <summary>
    /// <c>pipeline._ligature_codes</c>: a punctuation code inside a word, in the word's own font, that is the font's
    /// unmapped ligature (voted per (font, code) over the page's words against the lexicon).
    /// </summary>
    public static void LigatureCodes(Chars ch)
    {
        if (!HasVocab || ch.Font.Count == 0) return;
        List<string> txt = ch.Text, fnt = ch.Font;
        int n = txt.Count;

        bool Same(int i, int j) => 0 <= j && j < n && txt[j].Length > 0 && Len(txt[j]) == 1 && fnt[j] == fnt[i]
                                   && ch.Quarter[j] == ch.Quarter[i] && Math.Abs((double)ch.Size[j] - ch.Size[i]) <= 0.15 * PyMax(ch.Size[i], 1.0);

        (int, int) Word(int i)
        {
            int a = i - 1;
            while (a >= 0 && Same(i, a) && (IsAlpha(txt[a]) || txt[a] == txt[i])) a--;
            int b = i + 1;
            while (b < n && Same(i, b) && (IsAlpha(txt[b]) || txt[b] == txt[i])) b++;
            return (a + 1, b);
        }

        string Join(string g, string code, int a, int b)
        {
            var sb = new StringBuilder();
            for (int k = a; k < b; k++) sb.Append(txt[k] == code ? g : txt[k]);
            return sb.ToString();
        }

        var votes = new Dictionary<(string, string), List<(string G, int N)>>();
        var voteOrder = new List<(string, string)>();
        var sites = new List<(int I, int A, int B, bool Both)>();
        for (int i = 0; i < n; i++)
        {
            string c = txt[i];
            if (!LigPunct.Contains(c) || string.IsNullOrEmpty(fnt[i]) || PdfPage.MathFont.IsMatch(fnt[i])) continue;
            bool lt = Same(i, i - 1) && IsAlpha(txt[i - 1]);
            bool rt = Same(i, i + 1) && IsAlpha(txt[i + 1]);
            if (!(lt || rt)) continue;
            (int a, int b) = Word(i);
            sites.Add((i, a, b, lt && rt));
            var key = (fnt[i], c);
            foreach (string g in Ligs)
            {
                if (!InVocab(Join(g, c, a, b))) continue;
                if (!votes.TryGetValue(key, out List<(string G, int N)>? v))
                {
                    votes[key] = v = [];
                    voteOrder.Add(key);
                }

                int at = v.FindIndex(e => e.G == g);
                if (at < 0) v.Add((g, 1));
                else v[at] = (g, v[at].N + 1);
            }
        }

        var pick = new Dictionary<(string, string), string>();
        foreach (var key in voteOrder)
        {
            List<(string G, int N)> r = [.. votes[key].OrderBy(e => -e.N)];
            if (r[0].N >= 1 && (r.Count == 1 || r[0].N >= 2 * r[1].N)) pick[key] = r[0].G;
        }

        foreach ((int i, int a, int b, bool both) in sites)
        {
            if (!pick.TryGetValue((fnt[i], txt[i]), out string? g)) continue;
            string w = Join(g, txt[i], a, b);
            if (both || InVocab(w)) txt[i] = LigChar[g];
        }
    }

    /// <summary>
    /// <c>pipeline._dropped_ligatures</c>: a word not in the lexicon with a glyph-sized gap between two of its letters
    /// gets back the one ligature that fills the gap and makes it a lexicon word.
    /// </summary>
    public static void DroppedLigatures(List<TextLines.Segment> tsegs, Chars ch)
    {
        if (!HasVocab) return;
        List<string> txt = ch.Text;
        foreach (TextLines.Segment sg in tsegs)
        {
            if (sg.Quarter != 0) continue;
            bool changed = false;
            foreach (TextLines.Word w in sg.Words)
            {
                string t = w.Text;
                int[] tc = Py.CodePoints(t);
                if (tc.Length < 3 || !IsAlpha(t) || InVocab(t) || w.Chars.Count != tc.Length) continue;
                if (w.Chars.Any(c => Len(txt[c]) != 1)) continue;
                double size = PyMax(w.Size, 1.0);
                for (int k = 1; k < w.Chars.Count; k++)
                {
                    int a = w.Chars[k - 1], b = w.Chars[k];
                    if ((double)ch.Tight[b][0] - ch.Tight[a][2] < LigGap * size) continue;
                    string head = Py.FromCodePoints(tc[..k]), tail = Py.FromCodePoints(tc[k..]);
                    List<string> ok = Ligs.Where(g => InVocab(head + g + tail)).ToList();
                    if (ok.Count == 1)
                    {
                        bool upper = PyUnicode.IsUpper(char.ConvertFromUtf32(tc[k - 1]))
                                     && (k == tc.Length || PyUnicode.IsUpper(char.ConvertFromUtf32(tc[k])));
                        string g = upper ? ok[0].ToUpperInvariant() : ok[0];
                        w.Text = head + g + tail;
                        changed = true;
                        break;
                    }
                }
            }

            if (changed) sg.Text = string.Join(" ", sg.Words.Where(x => x.Text.Length > 0).Select(x => x.Text));
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, bool> MathFontCache = new();

    /// <summary><c>pipeline._is_math_font</c>: <c>pdfpage._MATH_FONT</c> on a font name (cached).</summary>
    public static bool IsMathFont(string? f) => !string.IsNullOrEmpty(f) && MathFontCache.GetOrAdd(f, x => PdfPage.MathFont.IsMatch(x));

    /// <summary><c>pipeline._is_wd2_font</c>: Wingdings 2.</summary>
    public static bool IsWd2Font(string? f) => !string.IsNullOrEmpty(f) && Wd2.IsMatch(f);

    private static bool IsMark(string c) => PyUnicode.Category(Cp(c))[0] == 'M';

    /// <summary>
    /// <c>pipeline.overlay_dups</c>: indices of mark glyphs whose ToUnicode repeats their cluster (Thai / Khmer /
    /// Gurmukhi fonts): a run of 1-4 characters equal to a run just before it, drawn over it and lower.
    /// </summary>
    public static List<int> OverlayDups(Chars ch)
    {
        List<string> t = ch.Text;
        int n = t.Count;
        var out_ = new List<int>();
        if (!Cx.IsMatch(string.Concat(t))) return out_;
        bool[] inv = (bool[])ch.Invisible.Clone();
        float[][] T = ch.Tight;
        bool SeqEq(int x, int y, int L)
        {
            for (int k = 0; k < L; k++)
                if (t[x + k] != t[y + k]) return false;
            return true;
        }

        bool AnyInv(int from, int L)
        {
            for (int k = from; k < from + L; k++)
                if (inv[k]) return true;
            return false;
        }

        (double X0, double X1, double H) Span(int from, int L)
        {
            float mn0 = T[from][0], mx2 = T[from][2], mx3 = T[from][3], mn1 = T[from][1];
            for (int k = from + 1; k < from + L; k++)
            {
                mn0 = NpMin(mn0, T[k][0]);
                mx2 = NpMax(mx2, T[k][2]);
                mx3 = NpMax(mx3, T[k][3]);
                mn1 = NpMin(mn1, T[k][1]);
            }

            return (mn0, mx2, mx3 - mn1);
        }

        for (int i = 1; i < n; i++)
        {
            if (inv[i] || !StartsCx(t[i])) continue;
            bool seen = false;
            for (int k = Math.Max(0, i - 8); k < i; k++)
                if (t[k] == t[i]) { seen = true; break; }
            if (!seen) continue;
            foreach (int L in (ReadOnlySpan<int>)[4, 3, 2, 1])
            {
                if (i + L > n) continue;
                var js = new List<int>();
                for (int j = Math.Max(0, i - L - 4); j < i - L + 1; j++)
                    if (SeqEq(j, i, L)) js.Add(j);
                if (js.Count == 0) continue;
                bool anyBase = false, anySpace = false;
                for (int k = i; k < i + L; k++)
                {
                    if (!IsMark(t[k]) && StartsCx(t[k])) anyBase = true;
                    if (PyUnicode.IsSpace(t[k])) anySpace = true;
                }

                if (AnyInv(i, L) || !anyBase || anySpace) continue;
                bool hit = false;
                foreach (int j in js)
                {
                    if (AnyInv(j, L)) continue;
                    (double a0, double a1, double ha) = Span(i, L);
                    (double b0, double b1, double hb) = Span(j, L);
                    if (PyMin(a1, b1) - PyMax(a0, b0) >= 0.5 * PyMax(1e-3, PyMin(a1 - a0, b1 - b0)) && ha <= Hr * hb
                        && !StartsVir(t[i - 1]))
                    {
                        hit = true;
                        break;
                    }
                }

                if (hit)
                {
                    for (int k = i; k < i + L; k++)
                    {
                        out_.Add(k);
                        inv[k] = true;
                    }

                    break;
                }
            }
        }

        return out_;
    }

    // re.match: at the start of the string
    private static bool StartsCx(string s) => s.Length > 0 && Cx.Match(s, 0, 1).Success && Cx.Match(s, 0, 1).Index == 0;
    private static bool StartsVir(string s) => s.Length > 0 && Vir.Match(s, 0, 1).Success;

    private static float NpMin(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Min(a, b);
    private static float NpMax(float a, float b) => float.IsNaN(a) || float.IsNaN(b) ? float.NaN : Math.Max(a, b);

    /// <summary>
    /// <c>pipeline._cmex_delimiters</c>: CMEX big delimiters at codes the text layer returns as whitespace get the character they
    /// draw; a stack of extension pieces becomes one glyph over their union (the other pieces made invisible).
    /// </summary>
    public static void CmexDelimiters(Chars ch)
    {
        int last = -1;
        for (int i = 0; i < ch.Count; i++)
        {
            string c = ch.Text[i];
            if (CmexWs.TryGetValue(c, out string? d) && !ch.Generated[i] && (ch.Font[i] ?? "").ToUpperInvariant().Contains("CMEX", StringComparison.Ordinal))
            {
                ch.Text[i] = d;
                if (last >= 0 && ch.Text[last] == ch.Text[i] && Math.Abs((double)ch.Tight[i][0] - ch.Tight[last][0]) < 2.0
                    && ch.Tight[i][1] <= (double)ch.Tight[last][3] + 3.0 && ch.Tight[i][3] >= (double)ch.Tight[last][1] - 3.0)
                {
                    foreach (float[][] B in (ReadOnlySpan<float[][]>)[ch.Tight, ch.Loose])
                    {
                        B[last][1] = PyMinF(B[last][1], B[i][1]);
                        B[last][3] = PyMaxF(B[last][3], B[i][3]);
                    }

                    ch.Invisible[i] = true;
                    continue;
                }

                last = i;
            }
            else if (!ch.Generated[i] && !PyUnicode.IsSpace(ch.Text[i]))
            {
                last = -1;
            }
        }
    }

    /// <summary><c>pipeline._reads_rightwards</c>: consecutive visible upside-down glyphs on one displayed line step
    /// rightwards (more than 70 % of same-line steps).</summary>
    public static bool ReadsRightwards(Chars ch, IReadOnlyList<int> vis)
    {
        List<int> idx = vis.Where(i => ch.Quarter[i] == 2).ToList();
        if (idx.Count < 20) return false;
        float[][] t = ch.Tight;
        long right = 0, left = 0;
        for (int k = 0; k + 1 < idx.Count; k++)
        {
            float[] a = t[idx[k]], b = t[idx[k + 1]];
            float h = NpMax(a[3] - a[1], 1.0f);
            bool same = MathF.Abs((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2) < 0.4f * h;
            if (same && b[0] > a[0] + 0.1f * h) right++;
            if (same && b[0] < a[0] - 0.1f * h) left++;
        }

        return right + left >= 10 && right > 0.7 * (right + left);
    }

    private static long[] Bincount(Chars ch, IReadOnlyList<int> vis, out int total)
    {
        var n = new long[4];
        total = 0;
        foreach (int i in vis)
        {
            int q = ch.Quarter[i];
            if (q < 0) continue;
            n[q]++;
            total++;
        }

        return n;
    }

    private static int ArgMax(long[] n)
    {
        int best = 0;
        for (int k = 1; k < n.Length; k++)
            if (n[k] > n[best]) best = k;
        return best;
    }

    /// <summary>
    /// <c>pipeline._upright_turn</c>: quarter turns (counter-clockwise) that bring the page's text upright: the direction
    /// of at least TURN_SHARE of the visible quarter-turn characters, when not 0. A page whose "upside down" glyphs step
    /// rightwards is upright: their quarters are set to 0 in place and 0 is returned.
    /// </summary>
    public static int UprightTurn(Chars ch, IReadOnlyList<int> vis)
    {
        long[] n = Bincount(ch, vis, out int total);
        if (total < MinLayerChars) return 0;
        int best = ArgMax(n);
        if (best != 0 && n[best] >= TurnShare * total)
        {
            if (best == 2 && ReadsRightwards(ch, vis))
            {
                for (int i = 0; i < ch.Quarter.Length; i++)
                    if (ch.Quarter[i] == 2) ch.Quarter[i] = 0;
                return 0;
            }

            return best;
        }

        return 0;
    }

    /// <summary><c>pipeline._side_turn</c>: the quarter (1-3) of a sizeable part of the page running another way, 0 when
    /// none.</summary>
    public static int SideTurn(Chars ch, IReadOnlyList<int> vis)
    {
        long[] n = Bincount(ch, vis, out int total);
        if (total == 0) return 0;
        n[0] = 0;
        int best = ArgMax(n);
        return n[best] >= SideMinChars && n[best] >= SideShare * total ? best : 0;
    }

    /// <summary><c>pipeline._run_length</c>: median length of the detector's lines in units of their height (box
    /// float32, H a Python float).</summary>
    public static double RunLength(IReadOnlyList<(float[] Box, double H)> lines)
    {
        if (lines.Count == 0) return 0.0;
        var v = new float[lines.Count];
        for (int k = 0; k < lines.Count; k++) v[k] = (lines[k].Box[2] - lines[k].Box[0]) / (float)PyMax(lines[k].H, 1.0);
        return FastNp.Median(v);
    }

    /// <summary>
    /// <c>pipeline._ink_artefact_spaces</c>: spaces the text layer put in between two Brahmic letters of one line where the
    /// rendered page shows no word gap (the blank-column run nearest the space is narrower than INK_SPACE x the size).
    /// </summary>
    public static HashSet<int> InkArtefactSpaces(Chars ch, GrayImage? gray)
    {
        List<string> t = ch.Text;
        int n = t.Count;
        var out_ = new HashSet<int>();
        if (gray is null || gray.Height < 2) return out_;
        int GH = gray.Height, GW = gray.Width;
        for (int i = 1; i < n - 1; i++)
        {
            if (t[i] != " " || !ch.Generated[i]) continue;
            int a = i - 1, b = i + 1;
            if (!(TextLines.IsBrahmic(t[a]) && TextLines.IsBrahmic(t[b])) || ch.Quarter[a] != 0 || ch.Quarter[b] != 0) continue;
            double s = ch.Size[a];
            float[] A = ch.Tight[a], B = ch.Tight[b];
            double gap = (double)B[0] - A[2];
            if (s <= 0 || !(-0.5 * s < gap && gap < 2.0 * s) || MathF.Abs((A[1] + A[3]) - (B[1] + B[3])) > (float)s) continue;
            double y0 = PyMinF(A[1], B[1]), y1 = PyMaxF(A[3], B[3]);
            double h = y1 - y0;
            int r0 = (int)(y0 + InkB0 * h), r1 = (int)(y0 + InkB1 * h) + 1;
            double x = ch.Tight[i][0];
            int lo = Math.Max(0, (int)(x - s)), hi = Math.Min(GW, (int)(x + s) + 1);
            if (r1 <= r0 || hi <= lo) continue;
            int ra = Math.Max(0, r0), rb = Math.Min(r1, GH);
            var col = new bool[hi - lo];
            for (int y = ra; y < rb; y++)
            for (int xx = lo; xx < hi; xx++)
                if (gray.Pixels[y * GW + xx] < 160) col[xx - lo] = true;
            (double D, int W)? best = null;
            int k = 0;
            while (k < col.Length)
            {
                if (!col[k])
                {
                    int m = k;
                    while (m < col.Length && !col[m]) m++;
                    double d = lo + k <= x && x <= lo + m ? 0 : Math.Min(Math.Abs(lo + k - x), Math.Abs(lo + m - x));
                    if (best is null || d < best.Value.D) best = (d, m - k);
                    k = m;
                }
                else
                {
                    k++;
                }
            }

            if (best is { } bb && bb.W < InkSpace * s && bb.D < 0.3 * s) out_.Add(i);
        }

        return out_;
    }

    /// <summary><c>pipeline._from_text</c>: a text-layer segment as a page <see cref="Seg"/>.</summary>
    public static Seg FromText(TextLines.Segment s) => new()
    {
        Text = s.Text, Box = Box.Copy(s.Box), Size = (float)s.Size, Bold = (float)s.Bold, Quarter = s.Quarter,
        Words = [.. s.Words.Select(w => new Word(Box.Copy(w.Box), w.Text))], Source = "text", Line = s.Line,
        Chars = [.. s.Words.Select(w => new List<int>(w.Chars))], WLoose = [.. s.Words.Select(w => Box.Copy(w.Loose))],
    };
}
