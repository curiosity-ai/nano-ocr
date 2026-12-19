using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;

namespace NanoOcr;

// Port of render.py: HTML for a page, its blocks in reading order (hyphen_join, MatchFirst and Vocab are in
// Render.Shared.cs). Every MYNA_* switch of the module is at its default: CROSS_BLOCK, TXTFIX, HEAD_LEVELS, OL_ITEMS and
// CJK_JOIN are all on.
public static partial class Render
{
    /// <summary><c>render._LIG_EXPAND</c>: ligature code points written as their letters.</summary>
    private static readonly (char Lig, string Letters)[] LigExpand =
        [('\uFB00', "ff"), ('\uFB01', "fi"), ('\uFB02', "fl"), ('\uFB03', "ffi"), ('\uFB04', "ffl"), ('\uFB05', "ft"), ('\uFB06', "st")];

    // Python's \s is str.isspace (which includes \x1c-\x1f); .NET's \s does not include those four.
    private const string S = @"[\s\x1c-\x1f]";
    private const string NotS = @"[^\s\x1c-\x1f]";
    // re.I: Python's case-insensitive [a-zA-Z] also matches U+0130, U+0131, U+017F and U+212A, and 'i' matches U+0130 / U+0131
    // (checked over every code point against CPython 3.13); spelled out instead of RegexOptions.IgnoreCase.
    private const string I = "[iI\u0130\u0131]";

    /// <summary><c>render._OL_MARK</c> (re.I): an item that carries its own marker ("1. ", "a) ", "(iv) ").</summary>
    private static readonly Regex OlMark = new(
        "^" + S + @"*(\(?\d{1,3}[.)]|\(?[a-zA-Z\u0130\u0131\u017F\u212A][.)]|\(?(?:" + I + "{1,3}|" + I + "[vVxX]|[vV]" + I + "{0,3}|[xX]" + I + "{0,2})[.)])" + S + "+" + NotS,
        RegexOptions.CultureInvariant);

    /// <summary><c>render._JUNK_HAN</c>.</summary>
    private static readonly Regex JunkHanRe = new("(?:[\u3400-\u9FFF](?:[ \u3000]*)){8,}", RegexOptions.CultureInvariant);

    /// <summary><c>render._CJK_SP</c>.</summary>
    private static readonly Regex CjkSp = new(
        "(?<=[\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF])[ \u3000]+(?=[\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF])", RegexOptions.CultureInvariant);

    // ------------------------------------------------------------------ code-point helpers (Python str indexing)

    private static int CodePointCount(string s)
    {
        int n = 0;
        for (int i = 0; i < s.Length; i++)
            if (!(char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]))) n++;
        return n;
    }

    /// <summary><c>s[-k]</c> as a code point (k &gt;= 1; the string holds at least k code points).</summary>
    private static int CpFromEnd(string s, int k)
    {
        int i = s.Length;
        int cp = 0;
        for (; k > 0; k--)
        {
            if (i >= 2 && char.IsLowSurrogate(s[i - 1]) && char.IsHighSurrogate(s[i - 2]))
            {
                cp = char.ConvertToUtf32(s[i - 2], s[i - 1]);
                i -= 2;
            }
            else
            {
                cp = s[i - 1];
                i -= 1;
            }
        }

        return cp;
    }

    /// <summary><c>s[:1]</c> as a code point, or -1 for the empty string.</summary>
    private static int FirstCp(string s) =>
        s.Length == 0 ? -1 : char.IsHighSurrogate(s[0]) && s.Length > 1 && char.IsLowSurrogate(s[1]) ? char.ConvertToUtf32(s[0], s[1]) : s[0];

    /// <summary><c>s[:-1]</c> (drops the last code point).</summary>
    private static string DropLast(string s) =>
        s.Length >= 2 && char.IsLowSurrogate(s[^1]) && char.IsHighSurrogate(s[^2]) ? s[..^2] : s[..^1];

    // c.islower() / c.isalnum() of a one-character string: the code point's own property (a cased lower-case letter)
    private static bool IsLowerCp(int cp) => cp >= 0 && PyUnicode.IsLower(cp) && !PyUnicode.IsUpper(cp) && !PyUnicode.IsTitle(cp);

    private static string LStrip(string s)
    {
        int i = 0;
        while (i < s.Length && PyUnicode.IsSpace(s[i])) i++;
        return s[i..];
    }

    /// <summary><c>_URL_TAIL.search(out)</c> (<c>(?:https?://|www\.)\S*$</c>): the last whitespace-free run holds a URL start.</summary>
    private static bool UrlTail(string s)
    {
        // \S* cannot cross whitespace, so the match lies in the run after the last whitespace character; `$` may also match
        // before a final "\n", which is whitespace, and then the run before it is the one that counts.
        int end = s.Length;
        if (end > 0 && s[end - 1] == '\n') end--;
        int start = end;
        while (start > 0 && !PyUnicode.IsSpace(s[start - 1])) start--;
        ReadOnlySpan<char> run = s.AsSpan(start, end - start);
        return run.Contains("http://", StringComparison.Ordinal) || run.Contains("https://", StringComparison.Ordinal)
            || run.Contains("www.", StringComparison.Ordinal);
    }

    /// <summary><c>_URL_CONT.match(t)</c> (<c>^[A-Za-z0-9/._%~#?=&amp;+-]+(?:\s|$)</c>).</summary>
    private static bool UrlCont(string t)
    {
        int i = 0;
        while (i < t.Length && (char.IsAsciiLetterOrDigit(t[i]) || "/._%~#?=&+-".Contains(t[i]))) i++;
        if (i == 0) return false;
        return i == t.Length || PyUnicode.IsSpace(t[i]);
    }

    private static bool EndsWithAny(string s, ReadOnlySpan<char> chars) => s.Length > 0 && chars.Contains(s[^1]);

    /// <summary>Python's <c>html.escape(s)</c> (quote=True).</summary>
    public static string HtmlEscape(string s)
    {
        if (s.AsSpan().IndexOfAny("&<>\"'") < 0) return s;
        var sb = new StringBuilder(s.Length + 16);
        foreach (char c in s)
        {
            sb.Append(c switch
            {
                '&' => "&amp;",
                '<' => "&lt;",
                '>' => "&gt;",
                '"' => "&quot;",
                '\'' => "&#x27;",
                _ => null,
            });
            if (c is not ('&' or '<' or '>' or '"' or '\'')) sb.Append(c);
        }

        return sb.ToString();
    }

    // ------------------------------------------------------------------ block text

    /// <summary>
    /// Port of <c>render.block_text</c>: the text of segments <paramref name="ids"/> of <paramref name="page"/>, joined
    /// line by line (a line-break hyphen the text layer marked is dropped unless it is a compound; a URL broken at the line
    /// end continues without a space; a hyphen at a line end is kept from the text layer, dropped from OCR, unless the
    /// lexicon / compound evidence says otherwise).
    /// </summary>
    public static string BlockText(Page page, IReadOnlyList<int> ids)
    {
        string @out = "";
        int? prevLine = null;
        foreach (int i in ids)
        {
            Seg s = page.Segs[i];
            string t = PyUnicode.Strip(s.Text);
            if (t.Length == 0) continue;
            bool newLine = s.Line != prevLine;
            if (@out.Length == 0)
            {
                @out = t;
            }
            else if (newLine && @out.EndsWith('\u00ad'))
            {
                @out = HyphenJoin(@out, t) == "keep" ? DropLast(@out) + "-" + t : DropLast(@out) + t;
            }
            else if (newLine && UrlTail(@out) && !EndsWithAny(@out, ".,;)") && UrlCont(t))
            {
                @out += t;
            }
            else if (newLine && @out.EndsWith('-') && CodePointCount(@out) > 1
                     && (PyUnicode.IsAlpha(CpFromEnd(@out, 2)) || PyUnicode.IsDigit(CpFromEnd(@out, 2)))
                     && (IsLowerCp(FirstCp(t)) || (PyUnicode.IsDigit(CpFromEnd(@out, 2)) && FirstCp(t) >= 0 && PyUnicode.IsAlnum(FirstCp(t)))))
            {
                string? d = HyphenJoin(@out, t);
                bool keep = s.Source == "text" ? d != "drop" : d == "keep";
                @out = keep ? @out + t : DropLast(@out) + t;
            }
            else
            {
                @out += " " + t;
            }

            prevLine = s.Line;
        }

        return @out.Replace('\u00ad', '-');
    }

    /// <summary>
    /// Port of <c>render._cross_block</c>: a paragraph broken across consecutive text blocks with a hyphenated word at the
    /// break has the word rejoined in the first block. Returns {block index: text} overrides.
    /// </summary>
    internal static Dictionary<int, string> CrossBlock(Page page)
    {
        var texts = new Dictionary<int, string>();
        var order = new List<int>();
        for (int k = 0; k < page.Blocks.Count; k++)
            if (page.Blocks[k].Label == "text") order.Add(k);
        for (int n = 0; n + 1 < order.Count; n++)
        {
            int i = order[n], j = order[n + 1];
            if (j != i + 1) continue;
            string a = texts.TryGetValue(i, out string? ta) ? ta : BlockText(page, page.Blocks[i].Segs);
            string b = texts.TryGetValue(j, out string? tb) ? tb : BlockText(page, page.Blocks[j].Segs);
            if (a.Length == 0 || b.Length == 0 || !(a.EndsWith('-') && CodePointCount(a) > 1 && PyUnicode.IsAlpha(CpFromEnd(a, 2)))
                || !IsLowerCp(FirstCp(b)))
                continue;
            string m = MatchFirst(b) ?? throw new InvalidOperationException("_FIRST.match(b) is None");   // Python: AttributeError
            texts[i] = HyphenJoin(a, b) == "keep" ? a + m : DropLast(a) + m;
            texts[j] = LStrip(b[m.Length..]);
        }

        return texts;
    }

    /// <summary>
    /// Port of <c>render._heading_levels</c>: {block index: level}. Headings in two or more size groups (sizes within 8 %
    /// are one group) get 1, 2, 3 by group, largest first; with one group they all stay level 2.
    /// </summary>
    internal static Dictionary<int, int> HeadingLevels(Page page)
    {
        var hs = new List<(int K, double V)>();
        for (int k = 0; k < page.Blocks.Count; k++)
        {
            Block bl = page.Blocks[k];
            if (bl.Label != "heading" || bl.Segs.Count == 0) continue;
            var sz = new List<double>();
            foreach (int i in bl.Segs)
                if (page.Segs[i].Size != 0) sz.Add(page.Segs[i].Size);   // `if size`: NaN is truthy, kept
            if (sz.Count == 0) continue;
            sz.Sort(PyFloatCompare);
            hs.Add((k, sz[sz.Count / 2]));
        }

        if (hs.Count < 2) return [];
        var distinct = new List<double>();
        foreach (var (_, v) in hs)
            if (!distinct.Contains(v)) distinct.Add(v);
        distinct.Sort((x, y) => PyFloatCompare(y, x));
        var groups = new List<List<double>>();
        foreach (double v in distinct)
        {
            if (groups.Count > 0 && v >= 0.92 * groups[^1][^1]) groups[^1].Add(v);
            else groups.Add([v]);
        }

        if (groups.Count < 2) return [];
        var rank = new Dictionary<double, int>();
        for (int g = 0; g < groups.Count; g++)
            foreach (double v in groups[g])
                rank[v] = Math.Min(g, 2);
        var lv = new Dictionary<int, int>();
        foreach (var (k, v) in hs) lv[k] = 1 + rank[v];
        return lv;
    }

    // sorted() of floats (no NaN in practice: a NaN size would make Python's sort order input-dependent)
    private static int PyFloatCompare(double a, double b) => a < b ? -1 : a > b ? 1 : 0;

    /// <summary><c>render._junk_han</c>: 8+ Han characters, one of them half or more: a texture read as Han, removed.</summary>
    private static string JunkHan(Match m)
    {
        string t = m.Value;
        var counts = new Dictionary<char, int>();
        int n = 0, top = 0;
        foreach (char c in t)
        {
            if (c is < '\u3400' or > '\u9FFF') continue;
            n++;
            counts[c] = counts.GetValueOrDefault(c) + 1;
            top = Math.Max(top, counts[c]);
        }

        return top >= 0.5 * n ? "" : t;
    }

    /// <summary>Whether a list block's text carries its own marker (<c>_OL_MARK</c>): <c>page_html</c> then writes it as a
    /// paragraph instead of a list item.</summary>
    internal static bool OlMarked(string text) => OlMark.IsMatch(text);

    /// <summary>
    /// The clean-up <c>page_html</c> applies to its whole output (ligatures expanded, junk Han removed, spaces between
    /// CJK characters dropped), applied to one piece of text. None of the three can match across an HTML tag or a line
    /// break, so applying them per block (or per table cell line) gives the text the page's HTML shows.
    /// </summary>
    internal static string CleanText(string s)
    {
        if (s.AsSpan().IndexOfAnyInRange('\uFB00', '\uFB06') >= 0)
            foreach (var (lig, letters) in LigExpand)
                s = s.Replace(lig.ToString(), letters);
        s = JunkHanRe.Replace(s, JunkHan);
        return CjkSp.Replace(s, "");
    }

    /// <summary>Port of <c>render.page_html</c>: the page's blocks as HTML, one element per line.</summary>
    public static string PageHtml(Page page)
    {
        var parts = new List<string>();
        bool inList = false;
        Dictionary<int, string> over = CrossBlock(page);
        Dictionary<int, int> lv = HeadingLevels(page);
        for (int k = 0; k < page.Blocks.Count; k++)
        {
            Block bl = page.Blocks[k];
            if (bl.Label == "list" && OlMark.IsMatch(BlockText(page, bl.Segs)))
            {
                if (inList)
                {
                    parts.Add("</ul>");
                    inList = false;
                }

                parts.Add($"<p>{HtmlEscape(BlockText(page, bl.Segs))}</p>");
                continue;
            }

            if (bl.Label == "list")
            {
                if (!inList)
                {
                    parts.Add("<ul>");
                    inList = true;
                }

                parts.Add($"<li>{HtmlEscape(BlockText(page, bl.Segs))}</li>");
                continue;
            }

            if (inList)
            {
                parts.Add("</ul>");
                inList = false;
            }

            if (bl.Label == "table" && !string.IsNullOrEmpty(bl.Html))
            {
                parts.Add(bl.Html);
                continue;
            }

            string t = over.TryGetValue(k, out string? o) ? o : BlockText(page, bl.Segs);
            if (t.Length == 0) continue;
            if (bl.Label == "heading")
            {
                int n = lv.GetValueOrDefault(k, 2);
                parts.Add($"<h{n}>{HtmlEscape(t)}</h{n}>");
            }
            else if (bl.Label == "code")
            {
                parts.Add($"<pre>{HtmlEscape(t)}</pre>");
            }
            else
            {
                parts.Add($"<p>{HtmlEscape(t)}</p>");
            }
        }

        if (inList) parts.Add("</ul>");
        string @out = string.Join("\n", parts);
        if (@out.AsSpan().IndexOfAnyInRange('\uFB00', '\uFB06') >= 0)
            foreach (var (lig, letters) in LigExpand)
                @out = @out.Replace(lig.ToString(), letters);
        @out = JunkHanRe.Replace(@out, JunkHan);
        @out = CjkSp.Replace(@out, "");
        return @out;
    }
}
