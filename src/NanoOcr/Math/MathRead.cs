using System.Collections.Concurrent;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using NanoOcr.Core;
using NanoOcr.Onnx;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>A formula read from a block: its character ids (in the order Python lists them) and its LaTeX.</summary>
public sealed record class MathForm(List<int> Members, string Latex);

/// <summary>
/// Port of <c>mathread.py</c>'s module functions: math cues in a text layer, the checks on a decoded formula, and the
/// post-decoding corrections <see cref="MathReader"/> applies.
/// <para>Python's module global <c>PAGE_MATHY</c> (set by the pipeline per text-layer page: the page has a math-font
/// glyph) is a parameter here, <c>pageMathy</c>; <see cref="PageMathy"/> computes it the way the pipeline does.
/// <c>MYNA_MATH_WEAKCUE</c> is off (its default).</para>
/// </summary>
public static class MathRead
{
    /// <summary><c>mathread.TRUST</c>: glyph characters whose own symbol is kept whatever the model reads.</summary>
    internal static readonly HashSet<string> Trust = ["\u25e6", "\u2218", "|", "\u2016", "\u27e8", "\u27e9"];

    private static readonly Dictionary<int, string> Alias = new()
    {
        ['−'] = "-", ['∗'] = "*", ['′'] = "'", ['⋅'] = "·", ['∣'] = "|",
    };

    private const string WeakSm = "=+<>|~\u00ac";

    /// <summary><c>mathread._TEX_TEXT_FONT</c>: TeX's roman text fonts, where = + &lt; &gt; are still formula cues.</summary>
    public static readonly Regex TexTextFont = new(
        @"(?i)^(cm(r|bx|ti|sl|ss|tt|csc|u)\d|lmroman|lmsans|lmmono|sfrm|sfbx|sfti|ecrm|ecbx|ecti|ecsl|ectt)",
        RegexOptions.CultureInvariant | RegexOptions.Compiled);

    private static readonly Regex EmptyFrac = new(@"\\frac\{\}|\\frac\{[^{}]*\}\{\}", RegexOptions.CultureInvariant);

    private static readonly ConcurrentDictionary<string, bool> MathFontCache = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, bool> TexFontCache = new(StringComparer.Ordinal);

    /// <summary><c>mathread._math_font</c> (= <c>pipeline._is_math_font</c>): the font is a math font.</summary>
    public static bool IsMathFont(string? font) =>
        !string.IsNullOrEmpty(font) && MathFontCache.GetOrAdd(font, f => PdfPage.MathFont.IsMatch(f));

    /// <summary><c>mathread.is_tex_text_font</c>.</summary>
    public static bool IsTexTextFont(string? font) =>
        !string.IsNullOrEmpty(font) && TexFontCache.GetOrAdd(font, f => TexTextFont.IsMatch(f));

    /// <summary>
    /// The pipeline's <c>_MR.PAGE_MATHY = bool(ch.font) and any(_MATH_FONT.search(f or "") for f in set(ch.font))</c>.
    /// </summary>
    public static bool PageMathy(IMathChars chars)
    {
        if (!chars.HasFonts) return false;
        for (int i = 0; i < chars.Count; i++)
            if (IsMathFont(chars.Font(i))) return true;
        return false;
    }

    /// <summary><c>mathread.looks_math</c>: a math cue (a math font, a math symbol or a math-alphabet letter).</summary>
    public static bool LooksMath(string c, string? font, bool pageMathy)
    {
        if (IsMathFont(font)) return true;
        if (c.Length == 0) return false;
        int o = FirstCodePoint(c);
        if (!pageMathy && o < 0x10000 && WeakSm.Contains((char)o) && !IsTexTextFont(font)) return false;
        return PyUnicode.Category(o) == "Sm" || (o >= 0x1D400 && o <= 0x1D7FF);
    }

    internal static int FirstCodePoint(string c) =>
        c.Length > 1 && char.IsHighSurrogate(c[0]) && char.IsLowSurrogate(c[1]) ? char.ConvertToUtf32(c[0], c[1]) : c[0];

    /// <summary><c>mathread._skip</c>: whitespace, variation selectors and invisible operators.</summary>
    internal static bool Skip(string c)
    {
        if (PyUnicode.IsSpace(c)) return true;
        if (c.Length == 0) return true;   // Python: ord('') raises; empty glyph texts never reach here
        int o = FirstCodePoint(c);
        return (o >= 0xFE00 && o <= 0xFE0F) || "⁡⁢⁣⁤​".Contains(c, StringComparison.Ordinal);
    }

    /// <summary><c>mathread.plausible</c>: a decoded formula that is really math.</summary>
    public static bool Plausible(string latex, IReadOnlyList<int> members, IMathChars chars, bool pageMathy)
    {
        bool cue = false;
        foreach (int i in members)
            if (LooksMath(chars.Text(i), chars.HasFonts ? chars.Font(i) : "", pageMathy)) { cue = true; break; }
        if (!cue) return false;
        if (EmptyFrac.IsMatch(latex)) return false;
        foreach (Rune r in latex.EnumerateRunes())
        {
            string cat = PyUnicode.Category(r.Value);
            if (!(cat.StartsWith('Z') || cat.StartsWith('C')) && !PyUnicode.IsSpace(r.Value)) return true;
        }

        return false;
    }

    /// <summary><c>mathread.horizontal</c>: glyphs in drawing order mostly step left to right on a line.</summary>
    public static bool Horizontal(IMathChars chars, IReadOnlyList<int> ids)
    {
        var xs = new List<double>();
        var ys = new List<double>();
        foreach (int i in ids.Order())
        {
            if (PyUnicode.IsSpace(chars.Text(i))) continue;
            ReadOnlySpan<float> t = chars.Tight(i);
            xs.Add(t[0]);
            ys.Add(t[1]);
        }

        if (xs.Count < 4) return true;
        int steps = 0, right = 0;
        for (int k = 1; k < xs.Count; k++)
        {
            double dx = xs[k] - xs[k - 1], dy = ys[k] - ys[k - 1];
            if (!(System.Math.Abs(dx) + System.Math.Abs(dy) > 0)) continue;
            steps++;
            if (dx > 0 && System.Math.Abs(dx) >= System.Math.Abs(dy)) right++;
        }

        if (steps < 3) return true;
        return (double)right / steps >= 0.5;
    }

    /// <summary>The glyph itself where the model gives no symbol (<c>str.translate(_ALIAS)</c>).</summary>
    internal static string Translate(string s)
    {
        var sb = new StringBuilder(s.Length);
        foreach (Rune r in s.EnumerateRunes())
        {
            if (Alias.TryGetValue(r.Value, out string? a)) sb.Append(a);
            else sb.Append(r.ToString());
        }

        return sb.ToString();
    }

    private static readonly (string O, string C, string Ot, string Ct)[] Pairs =
    [
        ("(", ")", "(", ")"), ("[", "]", "[", "]"), ("{", "}", @"\{", @"\}"), ("\u27e8", "\u27e9", @"\langle", @"\rangle"),
    ];

    /// <summary><c>str.count(sub)</c>: non-overlapping occurrences.</summary>
    internal static int Count(string s, string sub)
    {
        int n = 0;
        for (int at = s.IndexOf(sub, StringComparison.Ordinal); at >= 0; at = s.IndexOf(sub, at + sub.Length, StringComparison.Ordinal)) n++;
        return n;
    }

    /// <summary><c>mathread._absorb_delims</c>: an unmatched delimiter takes in its partner standing next to the formula as text.</summary>
    internal static List<MathForm> AbsorbDelims(List<MathForm> outp, IMathChars chars, IReadOnlyList<int> ids)
    {
        var seq = new List<int>();
        foreach (int i in ids.Order())
        {
            string t = chars.Text(i);
            if (t.Length > 0 && !PyUnicode.IsSpace(t) && !chars.Generated(i)) seq.Add(i);
        }

        var pos = new Dictionary<int, int>();
        for (int k = 0; k < seq.Count; k++) pos[seq[k]] = k;
        var taken = new HashSet<int>();
        foreach (MathForm f in outp) taken.UnionWith(f.Members);
        var res = new List<MathForm>();
        foreach (MathForm f in outp)
        {
            List<int> members = f.Members;
            string latex = f.Latex;
            var ks = members.Where(pos.ContainsKey).Select(m => pos[m]).ToList();
            if (ks.Count > 0)
            {
                int k0 = ks.Min(), k1 = ks.Max();
                foreach (var (o, c, ot, ct) in Pairs)
                {
                    int no = Count(latex, ot), nc = Count(latex, ct);
                    if (nc > no && k0 > 0 && chars.Text(seq[k0 - 1]) == o && !taken.Contains(seq[k0 - 1]))
                    {
                        latex = ot + latex;
                        members = [seq[k0 - 1], .. members];
                        taken.Add(seq[k0 - 1]);
                        k0--;
                    }
                    else if (no > nc && k1 + 1 < seq.Count && chars.Text(seq[k1 + 1]) == c && !taken.Contains(seq[k1 + 1]))
                    {
                        latex += ct;
                        members = [.. members, seq[k1 + 1]];
                        taken.Add(seq[k1 + 1]);
                        k1++;
                    }
                }
            }

            res.Add(new MathForm(members, latex));
        }

        return res;
    }

    /// <summary><c>mathread._script_end</c>: a glyph chained into a script in the base's size on its baseline continues the base's row.</summary>
    internal static long[] ScriptEnd(IReadOnlyList<MathNode> nodes, long[] rel, long[] parent0)
    {
        long[] parent = (long[])parent0.Clone();
        int n = nodes.Count;

        long Head(long j)
        {
            int steps = 0;
            while (j >= 0 && rel[j] == MathTree.NEXT && steps <= n) { j = parent[j]; steps++; }
            return j;
        }

        for (int j = 0; j < n; j++)
        {
            if (rel[j] != MathTree.NEXT || nodes[j].IsRule || nodes[j].Size == 0) continue;
            long h = Head(parent[j]);
            if (h < 0 || (rel[h] != MathTree.SUP && rel[h] != MathTree.SUB)) continue;
            long b = parent[h];
            long p = parent[j];
            if (b < 0 || nodes[(int)b].IsRule || nodes[(int)b].Size == 0 || nodes[(int)p].IsRule || nodes[(int)p].Size == 0) continue;
            double sj = nodes[j].Size, sb = nodes[(int)b].Size, sp = nodes[(int)p].Size;
            if (sp > 0.85 * sb || sj < 0.95 * sb) continue;
            double? oj = nodes[j].Oy, ob = nodes[(int)b].Oy;
            if (oj is null || ob is null || System.Math.Abs(oj.Value - ob.Value) > 0.15 * sb) continue;
            parent[j] = b;
        }

        return parent;
    }

    /// <summary><c>mathread._roots</c>: per node the START its parent chain reaches (-1 none, or TEXT).</summary>
    internal static long[] Roots(long[] rel, long[] parent)
    {
        int n = rel.Length;
        var root = new long[n];
        Array.Fill(root, -1);
        for (int i = 0; i < n; i++)
        {
            if (rel[i] == MathTree.TEXT) continue;
            long j = i;
            int steps = 0;
            while (j >= 0 && rel[j] != MathTree.START && steps <= n) { j = parent[j]; steps++; }
            root[i] = j >= 0 && rel[j] == MathTree.START ? j : -1;
        }

        return root;
    }

    /// <summary><c>mathread._repair</c>: the first node of each broken chain becomes a START.</summary>
    internal static (long[] Rel, long[] Parent) Repair(long[] rel0, long[] parent0)
    {
        long[] rel = (long[])rel0.Clone(), parent = (long[])parent0.Clone();
        for (int it = 0; it < rel.Length; it++)
        {
            long[] root = Roots(rel, parent);
            var bad = new List<int>();
            for (int i = 0; i < rel.Length; i++)
                if (rel[i] != MathTree.TEXT && root[i] < 0) bad.Add(i);
            if (bad.Count == 0) break;
            int top = bad[0];
            foreach (int i in bad)
                if (parent[i] < 0 || rel[parent[i]] == MathTree.TEXT) { top = i; break; }
            rel[top] = rel[top] != MathTree.PIECE ? MathTree.START : MathTree.TEXT;
            parent[top] = -1;
        }

        return (rel, parent);
    }
}

/// <summary>
/// Port of <c>mathread.MathReader</c>: GlyphTree over a text-layer block's glyphs and rules -> formulas as LaTeX.
/// </summary>
public sealed class MathReader
{
    private readonly IModelSession _sess;
    private readonly Dictionary<string, long> _vocab = new(StringComparer.Ordinal);
    private readonly Dictionary<long, string> _inv = [];
    private readonly HashSet<long>? _known;

    /// <summary>Character -> KaTeX command (<c>mathtree.CMD</c>, from <c>math_cmds.json</c> next to the meta file).</summary>
    public IReadOnlyDictionary<string, string> Cmd { get; }

    /// <summary><c>MathReader(onnx_path, meta_path, threads)</c>: <paramref name="onnxPath"/> is opened through
    /// <paramref name="provider"/> (<c>glyphtree.onnx</c> is served by <c>glyphtree_mt.onnx</c>).</summary>
    public MathReader(ModelProvider provider, string onnxPath, string metaPath)
    {
        _sess = provider.Open(onnxPath);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(metaPath));
        foreach (JsonProperty p in doc.RootElement.GetProperty("vocab").EnumerateObject())
        {
            long id = p.Value.GetInt64();
            _vocab[p.Name] = id;
            _inv[id] = p.Name;
        }

        if (doc.RootElement.TryGetProperty("font_families", out JsonElement fams) && fams.ValueKind == JsonValueKind.Array && fams.GetArrayLength() > 0)
        {
            _known = [];
            foreach (JsonElement f in fams.EnumerateArray())
            {
                string? s = f.ValueKind == JsonValueKind.String ? f.GetString() : null;
                _known.Add(string.IsNullOrEmpty(s) ? 1 : GlyphTree.FontBucket(s + "0"));
            }
        }

        string cmds = Path.Combine(Path.GetDirectoryName(metaPath) ?? "", "math_cmds.json");
        Cmd = File.Exists(cmds) ? MathTree.LoadCmds(cmds) : new Dictionary<string, string>();
    }

    /// <summary><c>MathReader.nodes</c>: training-format nodes for a block's characters (+ rules inside <paramref name="box"/>);
    /// -> (nodes, the character id of each node, -1 for a rule). <paramref name="rules"/>: [R*4] float32 pixel boxes.</summary>
    public (List<MathNode> Nodes, List<int> Src) Nodes(IMathChars chars, IReadOnlyList<int> ids, ReadOnlySpan<float> rules, ReadOnlySpan<float> box)
    {
        var nodes = new List<MathNode>();
        var src = new List<int>();
        foreach (int i in ids.Order())
        {
            string c = chars.Text(i);
            if (MathRead.Skip(c) || chars.Generated(i) || chars.Invisible(i)) continue;
            ReadOnlySpan<float> t = chars.Tight(i);
            float ox = chars.OriginX(i), oy = chars.OriginY(i);
            nodes.Add(new MathNode(c, chars.HasFonts ? chars.Font(i) : "", chars.Flags(i), chars.Size(i), t[0], t[1], t[2], t[3],
                float.IsNaN(ox) ? null : ox, float.IsNaN(oy) ? null : oy, false));
            src.Add(i);
        }

        if (rules.Length > 0 && nodes.Count > 0)
        {
            double med = FastNp.Median(nodes.Select(nd => nd.Size).ToArray());
            double pad = 0.5 * (med != 0 ? med : 10.0);   // float(median or 10.0)
            float padF = (float)pad;   // NEP 50: box[k] (float32) - pad is float32
            float bx0 = box[0] - padF, by0 = box[1] - padF, bx1 = box[2] + padF, by1 = box[3] + padF;
            for (int r = 0; r + 3 < rules.Length; r += 4)
            {
                if (rules[r] >= bx0 && rules[r + 2] <= bx1 && rules[r + 1] >= by0 && rules[r + 3] <= by1)
                {
                    nodes.Add(new MathNode("", "", 0, 0.0, rules[r], rules[r + 1], rules[r + 2], rules[r + 3], null, null, true));
                    src.Add(-1);
                }
            }
        }

        return (nodes, src);
    }

    /// <summary>
    /// <c>MathReader.read</c>: -> formulas [(char ids, latex)] in reading order, and the character ids read as text.
    /// <paramref name="pageMathy"/> is <c>mathread.PAGE_MATHY</c>.
    /// </summary>
    public (List<MathForm> Forms, List<int> Text) Read(IMathChars chars, IReadOnlyList<int> ids, ReadOnlySpan<float> rules,
        ReadOnlySpan<float> box, bool force = false, bool pageMathy = false)
    {
        if (!force)
        {
            bool any = false;
            foreach (int i in ids)
                if (MathRead.LooksMath(chars.Text(i), chars.HasFonts ? chars.Font(i) : "", pageMathy)) { any = true; break; }
            if (!any) return ([], [.. ids]);
        }

        if (!MathRead.Horizontal(chars, ids)) return ([], [.. ids]);
        var (nodes, src) = Nodes(chars, ids, rules, box);
        int n = nodes.Count;
        if (n == 0) return ([], [.. ids]);
        GlyphTreeInputs g = GlyphTree.Prepare(nodes, _vocab);
        long[] fonts = g.Fonts;
        if (_known is not null)
            for (int i = 0; i < n; i++)
                if (fonts[i] > 1 && !_known.Contains(fonts[i])) fonts[i] = 1;
        var mask = new bool[n];
        Array.Fill(mask, true);
        var feeds = new Dictionary<string, Tensor>
        {
            ["feats"] = Tensor.FromFloats(g.Feats, 1, n, GlyphTree.NFeat),
            ["ids"] = Tensor.FromLongs(g.Ids, 1, n),
            ["fonts"] = Tensor.FromLongs(fonts, 1, n),
            ["nb"] = Tensor.FromLongs(g.Nb, 1, n, GlyphTree.K),
            ["nbm"] = Tensor.FromBools(g.Nbm, 1, n, GlyphTree.K),
            ["ef"] = Tensor.FromFloats(g.Ef, 1, n, GlyphTree.K, GlyphTree.NEdge),
            ["mask"] = Tensor.FromBools(mask, 1, n),
        };
        Tensor[] outs = _sess.Run(["rel", "parent", "var", "sym"], feeds);
        float[] rl = outs[0].ToFloatArray(), pl = outs[1].ToFloatArray(), vl = outs[2].ToFloatArray(), sl = outs[3].ToFloatArray();
        int nPar = outs[1].Shape[^1], nSym = outs[3].Shape[^1];
        foreach (Tensor t in outs) t.Release();

        var rel = new long[n];
        var parent = new long[n];
        var sym = new string[n];
        var var = new int[n];
        for (int i = 0; i < n; i++)
        {
            rel[i] = Py.ArgMax(rl.AsSpan(i * GlyphTree.NRel, GlyphTree.NRel));
            int pslot = Py.ArgMax(pl.AsSpan(i * nPar, GlyphTree.K));
            parent[i] = rel[i] == MathTree.TEXT || rel[i] == MathTree.START ? -1 : g.Nb[i * GlyphTree.K + pslot];
            int k = Py.ArgMax(sl.AsSpan(i * nSym, nSym));
            string w = _inv.TryGetValue(k, out string? ww) ? ww : "";
            MathNode nd = nodes[i];
            if (w is "" or "<pad>" or "<unk>" or "<rule>")
                w = !nd.IsRule ? MathRead.Translate(nd.Char) : MathTree.FracSym;
            else if (nd.Char == "\u01eb" && !nd.IsRule)
                w = "\u03f5";   // the text layer has CMMI's \epsilon glyph to U+01EB (o ogonek)
            else if (MathRead.Trust.Contains(nd.Char) && !nd.IsRule)
                w = nd.Char;
            sym[i] = w;
            var[i] = Py.ArgMax(vl.AsSpan(i * GlyphTree.NVar, GlyphTree.NVar));
        }

        (rel, parent) = MathRead.Repair(rel, parent);
        // the negation slash reads as the head's ≠; over another relation (a PIECE that is not =) it negates that one
        for (int j = 0; j < n; j++)
        {
            long p = parent[j];
            if (rel[j] == MathTree.PIECE && p >= 0 && sym[p] == "\u2260" && nodes[j].Char is not ("=" or "") && !nodes[j].IsRule)
            {
                string x = Cmd.TryGetValue(nodes[j].Char, out string? cx) ? cx : nodes[j].Char;
                sym[p] = @"\not" + (x.StartsWith('\\') ? x : " " + x);
            }
        }

        parent = MathRead.ScriptEnd(nodes, rel, parent);
        var x0 = nodes.Select(nd => nd.X0).ToArray();
        var forms = MathTree.Decode(n, rel.Select(v => (int)v).ToArray(), parent.Select(v => (int)v).ToArray(), sym, var, x0, Cmd);
        long[] root = MathRead.Roots(rel, parent);
        var outp = new List<MathForm>();
        foreach (var (s, latex) in forms)
        {
            var members = new List<int>();
            for (int i = 0; i < n; i++)
                if (root[i] == s && src[i] >= 0) members.Add(src[i]);
            if (PyUnicode.Strip(latex).Length > 0 && members.Count > 0 && MathRead.Plausible(latex, members, chars, pageMathy))
                outp.Add(new MathForm(members, latex));
        }

        if (outp.Count > 0)
        {
            outp = MathRead.AbsorbDelims(outp, chars, ids);
            // two or three integral signs side by side are amsmath's \iint / \iiint
            outp = [.. outp.Select(f => f with { Latex = f.Latex.Replace(@"\int\int\int", @"\iiint").Replace(@"\int\int", @"\iint") })];
        }

        var mathChars = new HashSet<int>();
        foreach (MathForm f in outp) mathChars.UnionWith(f.Members);
        var text = new List<int>();
        foreach (int i in ids)
            if (!mathChars.Contains(i)) text.Add(i);
        return (outp, text);
    }
}
