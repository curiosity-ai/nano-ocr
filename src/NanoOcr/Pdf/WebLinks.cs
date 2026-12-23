using System.Text;
using NanoOcr.Core;

namespace NanoOcr.Pdf;

/// <summary>
/// Web and mail addresses written out in a page's text. A port of PDFium's <c>CPDF_LinkExtract</c> (core/fpdftext/cpdf_linkextract.cpp,
/// chromium/6462; BSD-3-Clause, see NOTICE), over the characters themselves: PDFium takes the address from a text that leaves out
/// control characters and the boxes from a list that has them, so its boxes slip on a page with such characters.
/// </summary>
internal static class WebLinks
{
    /// <summary>The boxes of each address found, in page space.</summary>
    public static List<RectF> Find(TextPage page)
    {
        var rects = new List<RectF>();
        List<TextChar> chars = page.Chars;
        int start = 0, pos = 0, n = chars.Count;
        bool hyphen = false, broken = false;
        while (pos < n)
        {
            TextChar c = chars[pos];
            bool last = pos == n - 1;
            if (c.Type != TextCharType.Generated && c.Unicode != ' ' && !last)
            {
                hyphen = c.Type == TextCharType.Hyphen || (c.Type == TextCharType.Normal && c.Unicode == '-');
                pos++;
                continue;
            }

            int count = pos - start;
            if (last)
            {
                count++;
            }
            else if (hyphen && c.Unicode is '\n' or '\r')
            {
                broken = true;   // the address goes on in the next line
                pos++;
                continue;
            }

            if (count > 5) Check(page, start, count, broken, rects);
            broken = false;
            start = ++pos;
        }

        return rects;
    }

    private static void Check(TextPage page, int start, int count, bool broken, List<RectF> rects)
    {
        // one UTF-16 unit per character, so an index into the text is one into the characters (less the line end left out)
        var b = new StringBuilder(count);
        for (int i = start; i < start + count; i++)
        {
            TextChar c = page.Chars[i];
            if (broken && c.Unicode is '\n' or '\r') continue;
            b.Append(c.Buffer == 0xFFFE ? '-' : c.Unicode is > 0 and <= 0xFFFF ? (char)c.Unicode : '\uFFFD');
        }

        int length = b.Length;
        while (length > 0 && b[length - 1] is ')' or ',' or '>' or '.')
        {
            length--;
            count--;
        }

        if (count <= 5) return;
        string text = b.ToString(0, length);
        if (Web(text) is { } web) rects.AddRange(page.Boxes(start + web.Start, web.Count));
        else if (IsMail(text)) rects.AddRange(page.Boxes(start, count));
    }

    private static (int Start, int Count)? Web(string text)
    {
        string s = text.ToLowerInvariant();
        int start = s.IndexOf("http", StringComparison.Ordinal);
        if (start >= 0)
        {
            int off = start + 4;
            if (s.Length > off + 4)
            {
                if (s[off] == 's') off++;
                if (string.CompareOrdinal(s, off, "://", 0, 3) == 0)
                {
                    off += 3;
                    int end = End(s, off, TrimBrackets(s, start, s.Length - 1));
                    if (end > off) return (start, end - start + 1);
                }
            }
        }

        start = s.IndexOf("www.", StringComparison.Ordinal);
        if (start < 0 || s.Length <= start + 4) return null;
        int e = End(s, start, TrimBrackets(s, start, s.Length - 1));
        return e > start + 4 ? (start, e - start + 1) : null;
    }

    // FindWebLinkEnding: without a path, what can end a host name (RFC 1123) or an IPv6 reference
    private static int End(string s, int start, int end)
    {
        if (s.IndexOf('/', start) >= 0) return end;
        if (start < s.Length && s[start] == '[')
        {
            int close = s.IndexOf(']', start + 1);
            if (close < 0) return end;
            end = close;
            if (end > start + 1 && end + 1 < s.Length && s[end + 1] == ':')
            {
                int off = end + 2;
                while (off < s.Length && char.IsAsciiDigit(s[off])) off++;
                if (off > end + 2) end = off - 1;
            }

            return end;
        }

        while (end > start && s[end] < 0x80 && !(char.IsAsciiDigit(s[end]) || char.IsAsciiLetterLower(s[end]) || s[end] == '.')) end--;
        return end;
    }

    // TrimExternalBracketsFromWebLink: a bracket or quote opened before the address ends it
    private static int TrimBrackets(string s, int start, int end)
    {
        for (int i = 0; i < start; i++)
        {
            char close = s[i] switch { '(' => ')', '[' => ']', '{' => '}', '<' => '>', '"' => '"', '\'' => '\'', _ => '\0' };
            if (close == '\0' || end < start) continue;
            int at = s.LastIndexOf(close, end, end - start + 1);
            if (at >= 0) end = at - 1;
        }

        return end;
    }

    // CheckMailLink
    private static bool IsMail(string s)
    {
        int at = s.IndexOf('@');
        if (at <= 0 || at == s.Length - 1) return false;
        int dot = at;
        for (int i = at; i > 0; i--)
        {
            char ch = s[i - 1];
            if (ch is '_' or '-' || IsAlnum(ch)) continue;
            if (ch != '.' || i == dot || i == 1)
            {
                if (i == at) return false;
                s = s[(i == dot ? i + 1 : i)..];
                break;
            }

            dot = i - 1;
        }

        at = s.IndexOf('@');
        if (at <= 0) return false;
        s = s.TrimEnd('.');
        int first = s.IndexOf('.', at + 1);
        if (first < 0 || first == at + 1) return false;
        dot = 0;
        for (int i = at + 1; i < s.Length; i++)
        {
            char ch = s[i];
            if (ch == '-' || IsAlnum(ch)) continue;
            if (ch != '.' || i == dot + 1) return dot > 0 && (i == dot + 1 ? i - 2 : i - 1) - at >= 3;
            dot = i;
        }

        return true;
    }

    private static bool IsAlnum(char c) => !char.IsSurrogate(c) && PyUnicode.IsAlnum((int)c);
}
