using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;
using MynaOcr.Core;

namespace MynaOcr;

/// <summary>
/// The pure math helpers of <c>pipeline.py</c>: the inline-math gate's features and score, the plain-read and
/// math-line tests, and how text-layer formulas are checked against prose and written into a block's segments.
/// Defaults of the module's switches: <c>PROSE_MATH = "PS"</c>, <c>PROSE_RELAX</c> on. Python's module global
/// <c>mathread.PAGE_MATHY</c> is the <c>pageMathy</c> parameter.
/// </summary>
public static class MathRules
{
    /// <summary><c>pipeline._MATH_SYM</c>: characters that make an OCR line a math-line candidate.</summary>
    public static readonly HashSet<int> MathSym = [.. "=±∫√∑∏≤≥∞∂∇πθαβγδλμσφωΔΣΠ^→⇒≈≠×÷".EnumerateRunes().Select(r => r.Value)];

    /// <summary><c>pipeline._MATH_CUES</c>.</summary>
    public static readonly HashSet<int> MathCues =
    [
        .. ("=\u2264\u2265\u00b1\u00d7\u00f7\u2211\u222b\u221a\u221e\u2202\u2248\u2260\u2212" +
            "\u03b1\u03b2\u03b3\u03b4\u03b5\u03b8\u03bb\u03bc\u03c0\u03c3\u03c6\u03c9\u0394\u03a3\u03a9").EnumerateRunes().Select(r => r.Value),
    ];

    /// <summary><c>pipeline._INL_STRUCT</c>: a read with structure (a script, or a math command).</summary>
    public static readonly Regex InlStruct = new(
        @"[\^_]|\\(frac|dfrac|sqrt|sum|int|prod|lim|partial|infty|nabla|cdot|times|leq?|geq?|neq|approx|pm|mp|in|notin|subset|subseteq|cup|cap|" +
        @"rightarrow|to|mapsto|equiv|sim|propto|mathbb|mathcal|hat|bar|vec|tilde|dot|overline|" +
        @"alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|" +
        @"upsilon|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)(?![A-Za-z])",
        RegexOptions.CultureInvariant);

    private static readonly Regex Scripts = new(@"[\^_]", RegexOptions.CultureInvariant);
    private static readonly Regex BigOps = new(@"\\(frac|sqrt|sum|int|prod|lim|partial|infty)", RegexOptions.CultureInvariant);
    private static readonly Regex Greek = new(
        @"\\(alpha|beta|gamma|delta|epsilon|varepsilon|theta|vartheta|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)",
        RegexOptions.CultureInvariant);
    private static readonly Regex Relations = new(@"[=<>+\-]|\\(leq?|geq?|neq|times|cdot|pm)", RegexOptions.CultureInvariant);

    /// <summary><c>pipeline._inl_feats</c>: features of one inline candidate for the learned acceptance gate. The host
    /// segment <c>sg</c> enters as <c>sgConf</c> (<c>sg.conf</c>), <c>sgWords</c> (<c>len(sg.words)</c>) and <c>sgSize</c>
    /// (<c>sg.size</c>; 0 or null: none).</summary>
    public static double[] InlFeats(double sc, double conf, string? latex, IReadOnlyList<string> covered, IReadOnlyList<string> core,
        bool lexall, double sgConf, int sgWords, double? sgSize, IReadOnlyList<int> idx, int nBox, int nDisp, int cues,
        double x0, double y0, double x1, double y1)
    {
        string t = latex ?? "";
        string w = string.Join(" ", covered);
        int wl = CodePointCount(w);
        int n = System.Math.Max(wl, 1);
        double h = System.Math.Max(y1 - y0, 1.0);
        int alpha = 0, digit = 0;
        foreach (Rune r in w.EnumerateRunes())
        {
            if (PyUnicode.IsAlpha(r.Value)) alpha++;
            if (PyUnicode.IsDigit(r.Value)) digit++;
        }

        bool tt = t.Length > 0;
        double size = sgSize is double sz && sz != 0 ? sz : h;
        return
        [
            sc, conf, tt ? 1 : 0, System.Math.Min(CodePointCount(t), 60) / 60.0,
            Scripts.IsMatch(t) ? 1 : 0, BigOps.IsMatch(t) ? 1 : 0, Greek.IsMatch(t) ? 1 : 0, Relations.IsMatch(t) ? 1 : 0,
            tt ? (MathV1.MathContent(t) ? 1 : 0) : 0.0, tt ? (InlinePlain(t) ? 1 : 0) : 1.0, tt ? (InlStruct.IsMatch(t) ? 1 : 0) : 0.0,
            lexall ? 1 : 0, sgConf, idx.Count / (double)System.Math.Max(sgWords, 1), idx.Count == sgWords ? 1 : 0,
            alpha / (double)n, digit / (double)n, System.Math.Min(core.Count, 6) / 6.0,
            core.Count > 0 ? (core.All(c => CodePointCount(c) <= 1) ? 1 : 0) : 1.0,
            System.Math.Min(nBox, 60) / 60.0, System.Math.Min(nDisp, 20) / 20.0, System.Math.Min(cues, 60) / 60.0,
            System.Math.Min((x1 - x0) / h, 20.0) / 20.0, h / System.Math.Max(size, 1.0),
        ];
    }

    /// <summary><c>pipeline._inl_feats</c> with the host segment.</summary>
    public static double[] InlFeats(double sc, double conf, string? latex, IReadOnlyList<string> covered, IReadOnlyList<string> core,
        bool lexall, Seg sg, IReadOnlyList<int> idx, int nBox, int nDisp, int cues, double x0, double y0, double x1, double y1) =>
        InlFeats(sc, conf, latex, covered, core, lexall, sg.Conf, sg.Words.Count, sg.Size, idx, nBox, nDisp, cues, x0, y0, x1, y1);

    private static int CodePointCount(string s)
    {
        int n = 0;
        foreach (Rune _ in s.EnumerateRunes()) n++;
        return n;
    }

    /// <summary>The learned inline-math acceptance gate (<c>inl_gate.npz</c>: w, b, mu, sd, thr); <c>pipeline._inl_gate</c>.</summary>
    public sealed class InlGate
    {
        public required double[] W { get; init; }
        public required double B { get; init; }
        public required double[] Mu { get; init; }
        public required double[] Sd { get; init; }
        /// <summary>Acceptance threshold (<c>_INL_G["thr"]</c>).</summary>
        public required double Thr { get; init; }

        /// <summary>Loads <c>inl_gate.npz</c> from the model folder.</summary>
        public static InlGate Load(string path)
        {
            var z = NpzDoubles(path);
            return new InlGate { W = z["w"], B = z["b"][0], Mu = z["mu"], Sd = z["sd"], Thr = z["thr"][0] };
        }

        /// <summary><c>_inl_gate(fv)</c>: sigmoid((fv - mu) / sd @ w + b), float64. The dot product is summed in order
        /// (numpy hands it to BLAS, whose order may differ in the last bits).</summary>
        public double Score(IReadOnlyList<double> fv)
        {
            double dot = 0;
            for (int i = 0; i < W.Length; i++) dot += (fv[i] - Mu[i]) / Sd[i] * W[i];
            return 1.0 / (1.0 + System.Math.Exp(-(dot + B)));
        }
    }

    /// <summary>The float64 arrays of an <c>.npz</c> file (<c>&lt;f8</c>, C order), by name.</summary>
    internal static Dictionary<string, double[]> NpzDoubles(string path)
    {
        var res = new Dictionary<string, double[]>(StringComparer.Ordinal);
        using ZipArchive zip = ZipFile.OpenRead(path);
        foreach (ZipArchiveEntry e in zip.Entries)
        {
            using var ms = new MemoryStream();
            using (Stream s = e.Open()) s.CopyTo(ms);
            byte[] b = ms.ToArray();
            int ver = b[6];
            int hl = ver == 1 ? BitConverter.ToUInt16(b, 8) : (int)BitConverter.ToUInt32(b, 8);
            int start = (ver == 1 ? 10 : 12) + hl;
            string header = Encoding.ASCII.GetString(b, ver == 1 ? 10 : 12, hl);
            if (!header.Contains("'<f8'", StringComparison.Ordinal) || header.Contains("'fortran_order': True", StringComparison.Ordinal))
                throw new InvalidDataException($"{path}/{e.Name}: expected a C-order float64 array ({header.Trim()})");
            var d = new double[(b.Length - start) / 8];
            Buffer.BlockCopy(b, start, d, 0, d.Length * 8);
            res[e.Name.EndsWith(".npy", StringComparison.Ordinal) ? e.Name[..^4] : e.Name] = d;
        }

        return res;
    }

    private static readonly Regex PlainWrap = new(@"\\(text|mathrm|mathit|mathbf|operatorname)\s*\{([^{}]*)\}", RegexOptions.CultureInvariant);
    private static readonly Regex PlainStrip = new(@"[{}\s~]", RegexOptions.CultureInvariant);
    private static readonly Regex PlainWord = new(@"^(?:[A-Za-z]{2,})\z", RegexOptions.CultureInvariant);
    private static readonly Regex PlainNumber = new(@"^(?:\d{1,4}([.,]\d+)?)\z", RegexOptions.CultureInvariant);
    private static readonly Regex PlainMarker = new(@"^(?:\(?[A-Za-z0-9]{1,3}[.)])\z", RegexOptions.CultureInvariant);

    /// <summary><c>pipeline._inline_plain</c>: a decoded inline crop not worth $...$ (a bare word, number / year, list marker).</summary>
    public static bool InlinePlain(string latex)
    {
        string s = PlainWrap.Replace(latex, "$2");
        s = PlainStrip.Replace(s, "");
        return PlainWord.IsMatch(s) || PlainNumber.IsMatch(s) || PlainMarker.IsMatch(s);
    }

    /// <summary><c>pipeline._math_line</c>: an OCR line that may hold a formula (not a paragraph, with a math symbol).</summary>
    public static bool MathLine(string text) =>
        CodePointCount(text) < 200 && text.EnumerateRunes().Any(r => MathSym.Contains(r.Value));

    private static readonly HashSet<string> ProseSym = [.. "~|‖¶†‡§°%#&*".Select(c => c.ToString())];
    private static readonly Regex Mathy = new(@"[_^\\=<>≤≥]", RegexOptions.CultureInvariant);

    /// <summary>
    /// <c>pipeline._prose_form</c>: a text-layer "formula" that is prose: (P) it swallows a run of 4+ letters in a non-math
    /// font, or (S) it is one prose symbol. <paramref name="chars"/>' fonts are <c>layer.chars.font</c> (<c>fnt</c>).
    /// </summary>
    public static bool ProseForm(MathForm form, IMathChars chars, bool pageMathy)
    {
        List<int> ids = form.Members;
        string latex = form.Latex;
        var vis = ids.Where(c => !PyUnicode.IsSpace(chars.Text(c))).ToList();
        if (vis.Count == 1 && ProseSym.Contains(chars.Text(vis[0]))) return true;
        bool relaxed = false;
        bool fnt = chars.HasFonts;
        if (!pageMathy && Mathy.IsMatch(latex))
            relaxed = !ids.Any(c => fnt && (PdfPage.MathFont.IsMatch(chars.Font(c)) || MathRead.TexTextFont.IsMatch(chars.Font(c))));
        if (relaxed || !Mathy.IsMatch(latex))
        {
            int run = 0, best = 0;
            foreach (int c in ids)
            {
                string ch = chars.Text(c);
                bool mathfont = fnt && PdfPage.MathFont.IsMatch(chars.Font(c));
                if (PyUnicode.IsAlpha(ch) && !mathfont)
                {
                    run++;
                    best = System.Math.Max(best, run);
                }
                else if (!PyUnicode.IsSpace(ch)) run = 0;
            }

            if (best >= 4) return true;
        }

        return false;
    }

    /// <summary>
    /// <c>pipeline._apply_math</c>: rewrite a block's segments with its formulas: each formula as LaTeX between $ ($$ in an
    /// equation block) where its first character comes in reading order; its other characters dropped.
    /// </summary>
    public static void ApplyMath(IList<Seg> segs, Block bl, IReadOnlyList<MathForm> forms, IMathChars chars, bool display)
    {
        var owner = new Dictionary<int, int>();
        for (int k = 0; k < forms.Count; k++)
            foreach (int c in forms[k].Members) owner[c] = k;
        var done = new HashSet<int>();
        string d = display ? "$$" : "$";
        foreach (int si in bl.Segs)
        {
            Seg s = segs[si];
            if (s.Chars.Count == 0 || !s.Chars.Any(wc => wc.Any(owner.ContainsKey))) continue;
            var words = new List<string>();
            int nw = System.Math.Min(s.Words.Count, s.Chars.Count);   // zip
            for (int w = 0; w < nw; w++)
            {
                string wt = s.Words[w].Text;
                List<int> wc = s.Chars[w];
                if (!wc.Any(owner.ContainsKey))
                {
                    words.Add(wt);
                    continue;
                }

                var buf = new StringBuilder();
                foreach (int c in wc)
                {
                    if (!owner.TryGetValue(c, out int k)) buf.Append(chars.Text(c));
                    else if (done.Add(k)) buf.Append(d).Append(forms[k].Latex).Append(d);
                }

                if (buf.Length > 0) words.Add(buf.ToString());
            }

            s.Text = string.Join(" ", words);
        }
    }
}
