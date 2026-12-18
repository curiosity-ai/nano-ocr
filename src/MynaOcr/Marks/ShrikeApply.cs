using System.Text;
using System.Text.RegularExpressions;
using MynaOcr.Core;
using MynaOcr.Pipeline;

namespace MynaOcr;

/// <summary>
/// Port of <c>shrike/apply.py</c>: runs of marked words, and marking detected spans in HTML (<see cref="MarkHtml"/>) or
/// Markdown (<see cref="MarkMarkdown"/>). Positions are code-point indices, as in Python; strings are handled as code-point
/// arrays internally.
/// </summary>
public static partial class ShrikeApply
{
    /// <summary><c>apply.CTX</c>: words of context kept on each side of a span.</summary>
    public const int Ctx = 6;

    /// <summary>
    /// Port of <c>apply.runs</c>: maximal runs of consecutive marked words on one line, strikes first then underlines:
    /// [(kind, [word indices])], kind "strike" or "under".
    /// </summary>
    public static List<(string Kind, List<int> Run)> Runs(IReadOnlyList<ShrikeWord> words, IReadOnlyList<(bool Strike, bool Under)> preds)
    {
        var @out = new List<(string, List<int>)>();
        for (int k = 0; k < 2; k++)
        {
            string kind = k == 0 ? "strike" : "under";
            var run = new List<int>();
            for (int i = 0; i < words.Count; i++)
            {
                bool on = k == 0 ? preds[i].Strike : preds[i].Under;
                if (on && run.Count > 0 && words[run[^1]].Line != words[i].Line)
                {
                    @out.Add((kind, run));
                    run = [];
                }

                if (on)
                {
                    run.Add(i);
                }
                else if (run.Count > 0)
                {
                    @out.Add((kind, run));
                    run = [];
                }
            }

            if (run.Count > 0) @out.Add((kind, run));
        }

        return @out;
    }

    /// <summary>Port of <c>apply.context</c>: up to <see cref="Ctx"/> words before and after a run, space-joined.</summary>
    public static (string Left, string Right) Context(IReadOnlyList<ShrikeWord> words, IReadOnlyList<int> run)
    {
        int a = run[0], b = run[^1];
        var left = new List<string>();
        for (int i = Math.Max(0, a - Ctx); i < a; i++) left.Add(words[i].Text);
        var right = new List<string>();
        for (int i = b + 1; i < Math.Min(words.Count, b + 1 + Ctx); i++) right.Add(words[i].Text);
        return (string.Join(" ", left), string.Join(" ", right));
    }

    // ------------------------------------------------------------------ Python regex classes

    private const string S = @"[\s\x1c-\x1f]";   // Python \s (str.isspace)
    private static readonly string Wc = PyRe.W;   // Python \w
    private static readonly string B = $"(?:(?<={Wc})(?!{Wc})|(?<!{Wc})(?={Wc}))";   // Python \b

    // Python re.IGNORECASE on an ASCII literal: each letter also matches its case partner, and i / s / k also match
    // U+0130 U+0131 / U+017F / U+212A (checked against CPython 3.13).
    private static string PyI(string lit)
    {
        var sb = new StringBuilder();
        foreach (char c in lit)
        {
            if (!char.IsAsciiLetter(c))
            {
                sb.Append(Regex.Escape(c.ToString()));
                continue;
            }

            char lo = char.ToLowerInvariant(c);
            sb.Append('[').Append(lo).Append(char.ToUpperInvariant(c));
            sb.Append(lo switch { 'i' => "\u0130\u0131", 's' => "\u017F", 'k' => "\u212A", _ => "" });
            sb.Append(']');
        }

        return sb.ToString();
    }

    /// <summary><c>apply._TAG</c>.</summary>
    private static readonly Regex Tag = new(@"</?[A-Za-z][A-Za-z0-9]*(?:" + S + "[^<>]{0,300})?/?>", RegexOptions.CultureInvariant);

    /// <summary><c>apply._EXISTING</c> (re.S).</summary>
    private static readonly Regex Existing = new(@"~~.+?~~|<(s|del|strike|u|ins)" + B + @"[^>]*>.*?</\1>",
        RegexOptions.CultureInvariant | RegexOptions.Singleline);

    /// <summary><c>apply._MARK_PAIR</c> (re.S | re.I). The back-reference compares case-insensitively, as Python's does.</summary>
    private static readonly Regex MarkPair = new(
        "~~(.+?)~~|<(" + PyI("s") + "|" + PyI("del") + "|" + PyI("strike") + "|" + PyI("u") + "|" + PyI("ins") + ")" + B
        + @"[^>]*>(.*?)</(?i:\2)" + S + "*>",
        RegexOptions.CultureInvariant | RegexOptions.Singleline);

    /// <summary><c>apply._LINKISH</c> (re.I).</summary>
    private static readonly Regex Linkish = new(
        PyI("http") + "[sS\u017F]?://|" + PyI("www") + @"\.|\]\(|<" + PyI("a") + B + "|" + B + @"(?:[\p{L}\p{N}_-])+\.(?:"
        + string.Join("|", new[] { "com", "org", "net", "gov", "edu", "io" }.Select(PyI)) + ")" + B,
        RegexOptions.CultureInvariant);

    /// <summary>
    /// Port of <c>apply.strip_marks</c>: removes strike / underline marks (~~x~~, &lt;s&gt;, &lt;del&gt;, &lt;strike&gt;,
    /// &lt;u&gt;, &lt;ins&gt;), keeping the text inside; with <paramref name="keepLinks"/> an underline around a URL or link stays.
    /// </summary>
    public static string StripMarks(string md, bool keepLinks = true) =>
        MarkPair.Replace(md, m =>
        {
            if (m.Groups[1].Success) return StripMarks(m.Groups[1].Value, keepLinks);
            string inner = m.Groups[3].Value;
            string tag = m.Groups[2].Value;
            if (keepLinks && PyLowerString(tag) is "u" or "ins" && Linkish.IsMatch(inner)) return m.Value;
            return StripMarks(inner, keepLinks);
        });

    // ------------------------------------------------------------------ code points

    /// <summary>Python <c>str.lower()</c> of a string (full mapping for U+0130; simple elsewhere).</summary>
    private static string PyLowerString(string s)
    {
        var sb = new StringBuilder(s.Length);
        foreach (Rune r in s.EnumerateRunes()) sb.Append(LowerCp(r.Value));
        return sb.ToString();
    }

    private static string LowerCp(int cp) =>
        cp == 0x130 ? "i\u0307" : Rune.ToLowerInvariant(new Rune(cp)).ToString();

    /// <summary>A string's code points and, for each UTF-16 index, the code-point index it falls in (length + 1 entries).</summary>
    private static (int[] Cps, int[] CpAt) CodePoints(string s)
    {
        int[] cps = Py.CodePoints(s);
        int[] at = new int[s.Length + 1];
        int k = 0;
        for (int i = 0; i < s.Length; i++)
        {
            at[i] = k;
            if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]))
            {
                at[i + 1] = k;
                i++;
            }

            k++;
        }

        at[s.Length] = k;
        return (cps, at);
    }

    /// <summary>The UTF-16 index of code point <paramref name="cp"/> of <paramref name="s"/>.</summary>
    private static int Utf16Index(string s, int cp)
    {
        int i = 0;
        for (int k = 0; k < cp && i < s.Length; k++)
            i += char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1]) ? 2 : 1;
        return i;
    }

    private static string FromCps(ReadOnlySpan<int> cps)
    {
        var sb = new StringBuilder(cps.Length);
        foreach (int c in cps) sb.Append(char.ConvertFromUtf32(c));
        return sb.ToString();
    }

    /// <summary>
    /// Port of <c>apply._compact</c>: word characters only (lower-cased), with each one's index in <paramref name="s"/>;
    /// the inside of HTML tags is skipped. Python's per-character <c>lower()</c> can give two code points (U+0130), so the
    /// two lists can differ in length, as in Python.
    /// </summary>
    private static (int[] Comp, int[] Idx) Compact(string s, int[] cps, int[] cpAt)
    {
        bool[]? skip = null;
        if (s.Contains('<'))
        {
            skip = new bool[cps.Length];
            foreach (Match m in Tag.Matches(s))
                for (int i = cpAt[m.Index]; i < cpAt[m.Index + m.Length]; i++) skip[i] = true;
        }

        var comp = new List<int>();
        var idx = new List<int>();
        for (int i = 0; i < cps.Length; i++)
        {
            if (!PyUnicode.IsAlnum(cps[i]) || (skip is not null && skip[i])) continue;
            idx.Add(i);
            comp.AddRange(Py.CodePoints(LowerCp(cps[i])));
        }

        return ([.. comp], [.. idx]);
    }

    private static (int[] Comp, int[] Idx) Compact(string s)
    {
        var (cps, at) = CodePoints(s);
        return Compact(s, cps, at);
    }

    /// <summary><c>apply._wordch</c>.</summary>
    private static bool WordCh(int ch) => PyUnicode.IsAlnum(ch) && ch < 0x2E80;

    /// <summary><c>apply._ctx_score</c>: common suffix of comp[:a] with left plus common prefix of comp[b:] with right.</summary>
    private static int CtxScore(int[] comp, int a, int b, int[] left, int[] right)
    {
        // Python slices clamp: comp[max(0, a - len(left)):a] and comp[b:b + len(right)]
        int lo = Math.Clamp(Math.Max(0, a - left.Length), 0, comp.Length), hi = Math.Clamp(a, 0, comp.Length);
        int n = 0;
        for (int i = hi - 1, j = left.Length - 1; i >= lo && j >= 0; i--, j--)
        {
            if (comp[i] != left[j]) break;
            n++;
        }

        int m = 0;
        int s0 = Math.Clamp(b, 0, comp.Length), e0 = Math.Clamp(b + right.Length, 0, comp.Length);
        for (int i = s0, j = 0; i < e0 && j < right.Length; i++, j++)
        {
            if (comp[i] != right[j]) break;
            m++;
        }

        return n + m;
    }

    private static int Find(int[] hay, int[] needle, int start)
    {
        if (start > hay.Length) return -1;
        int k = hay.AsSpan(start).IndexOf(needle);
        return k < 0 ? -1 : k + start;
    }

    private static bool Overlaps(List<(int S, int E)> used, int a, int b)
    {
        foreach (var (s0, e) in used)
            if (a < e && b > s0) return true;
        return false;
    }

    /// <summary><c>apply._pattern</c>: the span's words separated by whitespace, line breaks, hyphenation or inline markup.</summary>
    private static Regex? Pattern(string text)
    {
        string[] toks = PyUnicode.Split(text);
        if (toks.Length == 0) return null;
        string sep = @"(?:" + S + @"|\*|_|~|\\|</?" + Wc + "+[^>]{0,40}>)+";
        return new Regex($"(?<![\\p{{L}}\\p{{N}}_~])" + string.Join(sep, toks.Select(Regex.Escape)) + $"(?!{Wc})",
            RegexOptions.CultureInvariant);
    }

    /// <summary>
    /// Port of <c>apply._find</c>: (start, end) in md (code points) of the unmarked occurrence of text whose surroundings
    /// best match the span's context. Spans of fewer than 4 word characters must match whole words; longer ones may be
    /// stretched to the nearest word boundaries by at most half their length.
    /// </summary>
    private static (int A, int B)? FindSpan(string md, int[] mdCps, int[] mdAt, int[] comp, int[] idx, string text,
        List<(int S, int E)> used, string left, string right, (bool L, bool R) glue)
    {
        var (key, _) = Compact(text);
        if (key.Length == 0) return null;
        var (lk, _) = Compact(left);
        var (rk, _) = Compact(right);
        (int Sc, int A, int B)? best = null;
        if (key.Length < 4 && !(glue.L || glue.R))
        {
            Regex? pat = Pattern(text);
            if (pat is null) return null;
            foreach (Match m in pat.Matches(md))
            {
                int a = mdAt[m.Index], b = mdAt[m.Index + m.Length];
                if (Overlaps(used, a, b)) continue;
                int k = LowerBound(idx, a);
                int sc = lk.Length > 0 || rk.Length > 0 ? CtxScore(comp, k, k + key.Length, lk, rk) : 0;
                if (best is null || sc > best.Value.Sc) best = (sc, a, b);
            }

            return best is null ? null : (best.Value.A, best.Value.B);
        }

        int limit = Math.Max(2, key.Length / 2);
        int start = 0;
        while (true)
        {
            int k = Find(comp, key, start);
            if (k < 0) break;
            start = k + 1;
            int a0 = idx[k], b0 = idx[k + key.Length - 1] + 1;
            int a = a0, b = b0;
            while (a > 0 && !glue.L && WordCh(mdCps[a - 1])) a--;
            while (b < mdCps.Length && !glue.R && WordCh(mdCps[b])) b++;
            int extra = 0;
            for (int i = a; i < a0; i++) if (PyUnicode.IsAlnum(mdCps[i])) extra++;
            for (int i = b0; i < b; i++) if (PyUnicode.IsAlnum(mdCps[i])) extra++;
            if (extra > limit) continue;
            while (a > 0 && mdCps[a - 1] is '*' or '_') a--;
            while (b < mdCps.Length && mdCps[b] is '*' or '_') b++;
            if (Overlaps(used, a, b)) continue;
            int sc = CtxScore(comp, k, k + key.Length, lk, rk);
            if (best is null || sc > best.Value.Sc) best = (sc, a, b);
        }

        return best is null ? null : (best.Value.A, best.Value.B);
    }

    // bisect.bisect_left
    private static int LowerBound(int[] a, int x)
    {
        int lo = 0, hi = a.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) >>> 1;
            if (a[mid] < x) lo = mid + 1;
            else hi = mid;
        }

        return lo;
    }

    /// <summary>
    /// Port of <c>apply._find_fuzzy</c>: like <c>_find</c>, for text read by OCR (a few wrong letters): candidate places
    /// come from exact 4-letter pieces of the span, and the best window with a character similarity
    /// (<c>difflib.SequenceMatcher(autojunk=False).ratio()</c>) of at least <paramref name="minRatio"/> wins.
    /// </summary>
    private static (int A, int B)? FindFuzzy(int[] mdCps, int[] comp, int[] idx, string text, List<(int S, int E)> used,
        string left, string right, double minRatio = 0.8)
    {
        var (key, _) = Compact(text);
        if (key.Length < 8) return null;
        var (lk, _) = Compact(left);
        var (rk, _) = Compact(right);
        var starts = new SortedSet<int>();
        for (int off = 0; off < key.Length - 3; off += 2)
        {
            int[] piece = key[off..(off + 4)];
            int k = Find(comp, piece, 0);
            int n = 0;
            while (k >= 0 && n < 50)
            {
                starts.Add(Math.Max(0, k - off));
                n++;
                k = Find(comp, piece, k + 1);
            }
        }

        ((double R, int Ctx) Sc, int A, int B)? best = null;
        foreach (int st in starts)
        {
            // Python iterates the set {len-2, len, len+2}: small ints hash to themselves, so a set of these three
            // non-negative values iterates in ascending order modulo the table size 8.
            foreach (int ln in SetOrder(key.Length - 2, key.Length, key.Length + 2))
            {
                int hi = Math.Clamp(st + ln, 0, comp.Length), lo = Math.Min(st, comp.Length);
                if (ln <= 0) hi = lo;   // a slice with a negative / zero length is empty
                int[] win = comp[lo..Math.Max(lo, hi)];
                double r = SequenceMatcherRatio(win, key);
                if (r < minRatio || win.Length == 0) continue;
                int a = idx[st], b = idx[Math.Min(st + win.Length, idx.Length) - 1] + 1;
                while (a > 0 && WordCh(mdCps[a - 1])) a--;
                while (b < mdCps.Length && WordCh(mdCps[b])) b++;
                if (Overlaps(used, a, b)) continue;
                var sc = (Py.Round(r, 2), CtxScore(comp, st, st + win.Length, lk, rk));
                if (best is null || sc.Item1 > best.Value.Sc.R || (sc.Item1 == best.Value.Sc.R && sc.Item2 > best.Value.Sc.Ctx))
                    best = (sc, a, b);
            }
        }

        return best is null ? null : (best.Value.A, best.Value.B);
    }

    /// <summary>
    /// Iteration order of the Python set {a, b, c} of three small non-negative ints two apart: an int hashes to itself, the
    /// set's table has 8 slots, and values that differ by 2 or 4 never collide in it, so the order is by value mod 8.
    /// </summary>
    private static IEnumerable<int> SetOrder(int a, int b, int c) => new[] { a, b, c }.OrderBy(v => v & 7);

    /// <summary><c>difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()</c>: 2·matches / (len(a) + len(b)).</summary>
    internal static double SequenceMatcherRatio(int[] a, int[] b)
    {
        // b2j: for each element of b, its indices (no junk, no popularity pruning with autojunk=False)
        var b2j = new Dictionary<int, List<int>>();
        for (int j = 0; j < b.Length; j++)
        {
            if (!b2j.TryGetValue(b[j], out var l)) b2j[b[j]] = l = [];
            l.Add(j);
        }

        int matches = 0;
        var queue = new Stack<(int Alo, int Ahi, int Blo, int Bhi)>();
        queue.Push((0, a.Length, 0, b.Length));
        while (queue.Count > 0)
        {
            var (alo, ahi, blo, bhi) = queue.Pop();
            var (i, j, k) = LongestMatch(a, b, b2j, alo, ahi, blo, bhi);
            if (k == 0) continue;
            matches += k;
            if (alo < i && blo < j) queue.Push((alo, i, blo, j));
            if (i + k < ahi && j + k < bhi) queue.Push((i + k, ahi, j + k, bhi));
        }

        int la = a.Length, lb = b.Length;
        return la + lb > 0 ? 2.0 * matches / (la + lb) : 1.0;
    }

    /// <summary><c>SequenceMatcher.find_longest_match</c> without junk (so the junk-extension passes do nothing).</summary>
    private static (int I, int J, int K) LongestMatch(int[] a, int[] b, Dictionary<int, List<int>> b2j, int alo, int ahi, int blo, int bhi)
    {
        int besti = alo, bestj = blo, bestsize = 0;
        var j2len = new Dictionary<int, int>();
        for (int i = alo; i < ahi; i++)
        {
            var newj2len = new Dictionary<int, int>();
            if (b2j.TryGetValue(a[i], out var js))
            {
                foreach (int j in js)
                {
                    if (j < blo) continue;
                    if (j >= bhi) break;
                    int k = j2len.GetValueOrDefault(j - 1) + 1;
                    newj2len[j] = k;
                    if (k > bestsize)
                    {
                        besti = i - k + 1;
                        bestj = j - k + 1;
                        bestsize = k;
                    }
                }
            }

            j2len = newj2len;
        }

        // with no junk the "extend with junk" loops still extend over equal elements at both ends
        while (besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1]) { besti--; bestj--; bestsize++; }
        while (besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize]) bestsize++;
        return (besti, bestj, bestsize);
    }

    /// <summary>Port of <c>apply.mark_html</c>: <see cref="MarkMarkdown"/> for HTML output, &lt;s&gt;struck&lt;/s&gt; and &lt;u&gt;underlined&lt;/u&gt; everywhere.</summary>
    public static string MarkHtml(string html, IEnumerable<ShrikeSpan> spans, bool replace = true) =>
        MarkMarkdown(html, spans, html: true, replace: replace);

    /// <summary>
    /// Port of <c>apply.mark_markdown</c>: marks each span at its best-matching occurrence (~~text~~ / &lt;u&gt;text&lt;/u&gt;;
    /// &lt;s&gt; inside HTML tables, or everywhere with <paramref name="html"/>), longest spans first. With
    /// <paramref name="replace"/> the input's own strike / underline marks are removed first (underlines around links stay).
    /// </summary>
    public static string MarkMarkdown(string md, IEnumerable<ShrikeSpan> spans, bool html = false, bool replace = true)
    {
        if (replace) md = StripMarks(md);
        var (mdCps, mdAt) = CodePoints(md);
        var existing = new List<(int, int)>();
        foreach (Match m in Existing.Matches(md)) existing.Add((mdAt[m.Index], mdAt[m.Index + m.Length]));
        var usedS = new List<(int S, int E)>(existing);
        var usedU = new List<(int S, int E)>(existing);
        var norm = spans.Select(sp => (Kind: sp.Kind, sp.Text, sp.Left, sp.Right, Fuzzy: sp.Source == "image", Glue: (sp.GlueLeft, sp.GlueRight)))
            .OrderBy(s => -Py.CodePoints(s.Text).Length)   // sorted(): stable
            .ToList();
        var (comp, idx) = Compact(md, mdCps, mdAt);   // md does not change while marks are found
        var marks = new List<(int A, int B, char K)>();
        foreach (var (kind, text, left, right, fuzzy, glue) in norm)
        {
            char k = kind is "strike" or "strikeout" ? 's' : 'u';
            var used = k == 's' ? usedS : usedU;
            var hit = FindSpan(md, mdCps, mdAt, comp, idx, text, used, left, right, glue);
            if (hit is null && fuzzy) hit = FindFuzzy(mdCps, comp, idx, text, used, left, right);
            if (hit is null) continue;
            used.Add(hit.Value);
            marks.Add((hit.Value.A, hit.Value.B, k));
        }

        return marks.Count > 0 ? RenderMarks(md, mdCps, mdAt, marks, html) : md;
    }

    /// <summary>
    /// Port of <c>apply._render</c>: md with the (start, end, kind) marks inserted, well nested: marks close before and
    /// re-open after any HTML tag, an inner mark closes and re-opens where an outer one ends, and whitespace stays outside.
    /// </summary>
    private static string RenderMarks(string md, int[] cps, int[] at, List<(int A, int B, char K)> marks, bool html)
    {
        var cutSet = new SortedSet<int> { 0, cps.Length };
        foreach (var (a, b, _) in marks)
        {
            cutSet.Add(a);
            cutSet.Add(b);
        }

        var tags = new Dictionary<int, int>();
        foreach (Match m in Tag.Matches(md))
        {
            int s0 = at[m.Index], e0 = at[m.Index + m.Length];
            cutSet.Add(s0);
            cutSet.Add(e0);
            tags[s0] = e0;
        }

        int[] cuts = [.. cutSet];
        HashSet<char> Active(int p)
        {
            var s = new HashSet<char>();
            foreach (var (a, b, k) in marks)
                if (a <= p && p < b) s.Add(k);
            return s;
        }

        int EndOf(char k, int p)
        {
            int best = int.MinValue;
            foreach (var (a, b, kk) in marks)
                if (kk == k && a <= p && p < b) best = Math.Max(best, b);
            return best;
        }

        var buf = new List<string>();
        var stack = new List<(char K, string Closer, int At)>();

        void CloseTop()
        {
            var (_, c, atIdx) = stack[^1];
            stack.RemoveAt(stack.Count - 1);
            var tail = new List<string>();
            while (buf.Count > atIdx + 1 && PyUnicode.Strip(buf[^1]).Length == 0)
            {
                tail.Add(buf[^1]);
                buf.RemoveAt(buf.Count - 1);
            }

            if (buf.Count == atIdx + 1) buf.RemoveAt(buf.Count - 1);   // nothing but whitespace inside: drop the empty mark
            else buf.Add(c);
            tail.Reverse();
            buf.AddRange(tail);
        }

        for (int n = 0; n + 1 < cuts.Length; n++)
        {
            int p = cuts[n], q = cuts[n + 1];
            string piece = FromCps(cps.AsSpan(p, q - p));
            HashSet<char> want = tags.ContainsKey(p) ? [] : Active(p);
            int firstOut = stack.FindIndex(e => !want.Contains(e.K));
            if (firstOut >= 0)
                while (stack.Count > firstOut) CloseTop();
            var open = want.Where(k => !stack.Any(e => e.K == k)).ToList();
            string stripped = LStrip(piece);
            string lead = piece[..(piece.Length - stripped.Length)];
            if (lead.Length > 0 && open.Count > 0)
            {
                buf.Add(lead);
                piece = piece[lead.Length..];
            }

            // ties (both marks end here) broken by kind
            foreach (char k in open.OrderBy(k => -(long)EndOf(k, p)).ThenBy(k => k))
            {
                string o, c;
                if (k == 's')
                {
                    bool asHtml = html || InTable(md, Utf16Index(md, p));
                    (o, c) = asHtml ? ("<s>", "</s>") : ("~~", "~~");
                }
                else
                {
                    (o, c) = ("<u>", "</u>");
                }

                buf.Add(o);
                stack.Add((k, c, buf.Count - 1));
            }

            buf.Add(piece);
        }

        while (stack.Count > 0) CloseTop();
        return string.Concat(buf);
    }

    private static string LStrip(string s)
    {
        int i = 0;
        while (i < s.Length && PyUnicode.IsSpace(s[i])) i++;
        return s[i..];
    }

    /// <summary><c>apply._in_html_block(md, pos)</c>: pos (a UTF-16 index here) lies inside an HTML table.</summary>
    private static bool InTable(string md, int pos)
    {
        int o = md.AsSpan(0, pos).LastIndexOf("<table", StringComparison.Ordinal);   // md.rfind("<table", 0, pos)
        return o >= 0 && md.AsSpan(o, pos - o).IndexOf("</table>", StringComparison.Ordinal) < 0;
    }
}
