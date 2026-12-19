using System.Text.RegularExpressions;
using NanoOcr.Core;
using NanoOcr.Imaging;
using NanoOcr.Pipeline;

namespace NanoOcr;

public sealed partial class Converter
{
    /// <summary><c>self._inl</c>: the formula detector's inline boxes, kept for the pass after layout.</summary>
    private sealed class InlineState
    {
        public required List<FormulaBox> Boxes { get; init; }
        public Func<double, double, double, double, bool>? LayerCover { get; init; }
        public List<float[]> Disp { get; set; } = [];
    }

    private static readonly HashSet<int> CueSet = [.. MathRules.MathCues, .. "+^\u221a\u222b\u2211".EnumerateRunes().Select(r => r.Value)];

    private static readonly Regex TextWrap = new(@"\\(mathrm|text|operatorname)\s*\{([^{}]*)\}", RegexOptions.CultureInvariant);
    private static readonly Regex ConnWord = new(@"^[A-Za-z]{1,4}\z", RegexOptions.CultureInvariant);

    private float[] InkOf(GrayImage g) => Crop.InkMap(g, _crop).Data;

    private bool IsEqLabel(string text) => BlockRules.EqLabelRe().IsMatch(PyUnicode.Strip(text));

    private IReadOnlySet<string>? Lex => MainRec.Lex?.Set;

    /// <summary>The crop <c>gray[max(0, int(ya)):min(H, int(yb)), max(0, int(xa)):min(W, int(xb))]</c>.</summary>
    private static GrayImage Cut(GrayImage gray, double xa, double ya, double xb, double yb) =>
        PipelineOps.Slice(gray, System.Math.Max(0, (long)ya), System.Math.Min(gray.Height, (long)yb),
            System.Math.Max(0, (long)xa), System.Math.Min(gray.Width, (long)xb));

    /// <summary><c>_scan_math_v1</c>: the formula-region detector pass, then the display proposer.</summary>
    private List<Seg> ScanMathV1(GrayImage gray, List<Seg> segs, Func<double, double, double, double, bool>? layerCover = null)
    {
        List<Seg> out_ = ScanMathV1Core(gray, segs, layerCover);
        return ProposeDisplay(gray, out_, layerCover);
    }

    /// <summary>
    /// <c>_propose_display</c>: on a math-heavy page, OCR lines the detector did not box that look like display math are
    /// read by the crop reader; a confident math read replaces the line by a $$latex$$ segment.
    /// </summary>
    private List<Seg> ProposeDisplay(GrayImage gray, List<Seg> segs, Func<double, double, double, double, bool>? layerCover)
    {
        int H = gray.Height, W = gray.Width;
        List<int> ocr = [.. Enumerable.Range(0, segs.Count).Where(k => segs[k].Source == "ocr" && segs[k].Text.Length > 0)];
        int ndisp = ocr.Count(k => segs[k].Text.Contains("$$", StringComparison.Ordinal));
        int cues = ocr.Sum(k => segs[k].Text.EnumerateRunes().Count(r => CueSet.Contains(r.Value)));
        if (ndisp == 0 && cues < PipelineOps.PropCues) return segs;
        List<float[]> wide = [.. ocr.Where(k => !segs[k].Text.Contains('$')).Select(k => segs[k].Box)];
        if (wide.Count == 0) return segs;
        float wmax = wide.Select(b => b[2] - b[0]).Max();
        List<float[]> longl = [.. wide.Where(b => b[2] - b[0] >= 0.5 * wmax)];
        double cx0 = FastNp.Median(longl.Select(b => (double)b[0]).ToArray()), cx1 = FastNp.Median(longl.Select(b => (double)b[2]).ToArray());
        double colw = System.Math.Max(1.0, cx1 - cx0), colc = (cx0 + cx1) / 2;
        IReadOnlySet<string>? lex = Lex;
        var cand = new List<int>();
        foreach (int k in ocr)
        {
            Seg sg = segs[k];
            string t = PyUnicode.Strip(sg.Text);
            if (t.Contains('$') || PipelineOps.Len(t) < 2 || BlockRules.EqLabelRe().IsMatch(t)) continue;
            int nc = t.EnumerateRunes().Count(r => CueSet.Contains(r.Value));
            string first = t.EnumerateRunes().First().ToString();
            bool eq = first is "=" or "\u2234";
            if (!((eq && nc >= 1) || nc >= 2)) continue;
            List<string> words = [.. PyUnicode.Split(t).Select(w => PipelineOps.StripChars(w, ".,;:!?'\"()[]"))
                .Where(w => PipelineOps.Len(w) >= 3 && PyUnicode.IsAlpha(w))];
            if (lex is not null && words.Count >= 3 && words.Count(w => lex.Contains(Render.PyLower(w))) >= 0.5 * words.Count) continue;
            float[] b = sg.Box;
            double wd = b[2] - b[0];
            bool centred = System.Math.Abs(((double)b[0] + b[2]) / 2 - colc) < 0.08 * colw && wd < 0.8 * colw;
            if (!(centred || wd < 0.6 * colw)) continue;
            if (layerCover is not null && layerCover(b[0], b[1], b[2], b[3])) continue;
            cand.Add(k);
        }

        var nw = new Dictionary<int, Seg>();
        foreach (int k in cand.Take(PipelineOps.PropMax))
        {
            Seg sg = segs[k];
            float[] b = sg.Box;
            double h = b[3] - b[1];
            float m = (float)(PipelineOps.MathV1Margin * System.Math.Max(h, 4.0));
            GrayImage crop = PipelineOps.Slice(gray, System.Math.Max(0, (long)(b[1] - m)), System.Math.Min(H, (long)(b[3] + m)),
                System.Math.Max(0, (long)(b[0] - m)), System.Math.Min(W, (long)(b[2] + m)));
            if (crop.Width * crop.Height < 64) continue;
            MathV1Read r = MathV1!.Read(crop, InkOf);
            if (string.IsNullOrEmpty(r.Latex) || r.Conf < PipelineOps.MathV1Conf || !MathV1.MathContent(r.Latex) || MathRules.InlinePlain(r.Latex)) continue;
            float[] bx = [b[0], b[1], b[2], b[3]];
            string t_ = "$$" + r.Latex + "$$";
            nw[k] = new Seg
            {
                Text = t_, Box = bx, Size = sg.Size != 0 ? sg.Size : h, Source = "ocr", Conf = r.Conf, Words = [new Word(Box.Copy(bx), t_)],
                Line = 31_000 + nw.Count,
            };
        }

        if (nw.Count == 0) return segs;
        return [.. segs.Select((sg, k) => nw.TryGetValue(k, out Seg? s) ? s : sg)];
    }

    /// <summary>
    /// <c>_scan_math_v1_core</c>: formula-region detector on the page; each display box is read by the crop reader (row by
    /// row when it holds several equations); a confident math read replaces the OCR segments the box covers by one
    /// $$latex$$ segment. Equation labels stay text. The inline boxes are kept for <see cref="InlineAfterLayout"/>.
    /// </summary>
    private List<Seg> ScanMathV1Core(GrayImage gray, List<Seg> segs, Func<double, double, double, double, bool>? layerCover)
    {
        int H = gray.Height, W = gray.Width;
        if (!segs.Any(sg => sg.Source == "ocr" && sg.Text.EnumerateRunes().Any(r => CueSet.Contains(r.Value)))) return segs;
        int cueMin = Options.EffectiveTuning.MathCues;
        if (cueMin > 1 && segs.Where(sg => sg.Source == "ocr").Sum(sg => sg.Text.EnumerateRunes().Count(r => CueSet.Contains(r.Value))) < cueMin)
            return segs;   // not Python's: too few math cues on the page to look for formulas
        List<FormulaBox> boxes = MathV1!.Detect(gray, PipelineOps.MathV1Thr, PipelineOps.InlThr);
        List<FormulaBox> inl = [.. boxes.Where(b => b.Cls == 1)];
        _inl = inl.Count > 0 ? new InlineState { Boxes = inl, LayerCover = layerCover } : null;
        boxes = [.. boxes.Where(b => b.Cls == 0)];
        if (boxes.Count == 0) return segs;
        List<double> hs = [.. segs.Where(sg => sg.Size != 0 && sg.Source == "ocr").Select(sg => sg.Size)];
        double size = hs.Count > 0 ? FastNp.Median(hs.ToArray()) : 0.0;
        var used = new HashSet<int>();
        var nw = new List<Seg>();
        foreach (FormulaBox fb in boxes.OrderBy(z => -z.Score))
        {
            double x0 = System.Math.Max(0.0, fb.X0), y0 = System.Math.Max(0.0, fb.Y0), x1 = System.Math.Min(W, fb.X1), y1 = System.Math.Min(H, fb.Y1);
            if (x1 - x0 < 4 || y1 - y0 < 4) continue;
            if (layerCover is not null && layerCover(x0, y0, x1, y1)) continue;
            var cov = new List<int>();
            for (int k = 0; k < segs.Count; k++)
            {
                Seg sg = segs[k];
                if (used.Contains(k) || sg.Source != "ocr") continue;
                float[] b = sg.Box;
                double cx = ((double)b[0] + b[2]) / 2, cy = ((double)b[1] + b[3]) / 2;
                double ia = System.Math.Max(0.0, System.Math.Min(x1, b[2]) - System.Math.Max(x0, b[0]))
                            * System.Math.Max(0.0, System.Math.Min(y1, b[3]) - System.Math.Max(y0, b[1]));
                double ar = System.Math.Max(1.0, (double)(b[2] - b[0]) * (double)(b[3] - b[1]));
                if ((x0 <= cx && cx <= x1 && y0 <= cy && cy <= y1) || ia >= 0.5 * ar) cov.Add(k);
            }

            if (cov.Count == 0) continue;
            List<int> labels = [.. cov.Where(k => IsEqLabel(segs[k].Text)
                && !(x0 + 0.25 * (x1 - x0) <= ((double)segs[k].Box[0] + segs[k].Box[2]) / 2 && ((double)segs[k].Box[0] + segs[k].Box[2]) / 2 <= x1 - 0.25 * (x1 - x0)))];
            if (labels.Count == cov.Count) continue;
            List<int> body = [.. cov.Where(k => !labels.Contains(k))];
            string jt = string.Concat(body.Select(k => segs[k].Text));
            if (PipelineOps.CjkShare(jt) > 0.2 && PipelineOps.CjkCount(jt) >= 3) continue;
            double rx0 = x0, rx1 = x1;
            double m = PipelineOps.MathV1Margin * System.Math.Max(y1 - y0, 4.0);
            GrayImage crop = Cut(gray, rx0 - m, y0 - m, rx1 + m, y1 + m);
            if (crop.Width * crop.Height < 64) continue;
            MathV1Read whole = MathV1.Read(crop, InkOf);
            string latex = whole.Latex;
            double conf = whole.Conf;
            var rreads = new List<(string L, double C, (double, double, double, double) B)>();
            int ib = (int)System.Math.Max(0, y0), ia_ = (int)System.Math.Max(0, rx0);
            GrayImage boxG = PipelineOps.Slice(gray, ib, (long)System.Math.Min(H, y1), ia_, (long)System.Math.Min(W, rx1));
            if (boxG.Width * boxG.Height >= 256)
            {
                List<(double, double, double, double)> lines_ = [.. body.Select(k => ((double)segs[k].Box[0] - ia_, (double)segs[k].Box[1] - ib,
                    (double)segs[k].Box[2] - ia_, (double)segs[k].Box[3] - ib))];
                List<(int X0, int Y0, int X1, int Y1)> rows = PageOps.MathPieces(Crop.InkMap(boxG, _crop), lines_);
                if (rows.Count > 0 && labels.Count > 0)
                {
                    List<(double X0, double Y0, double X1, double Y1)> lab = [.. labels.Select(k => ((double)segs[k].Box[0] - ia_, (double)segs[k].Box[1] - ib,
                        (double)segs[k].Box[2] - ia_, (double)segs[k].Box[3] - ib))];
                    rows = [.. rows.Where(r => !lab.Any(lb => System.Math.Min(r.X1, lb.X1) - System.Math.Max(r.X0, lb.X0) > 0.5 * (r.X1 - r.X0)
                                                                && System.Math.Min(r.Y1, lb.Y1) > System.Math.Max(r.Y0, lb.Y0)))];
                    if (rows.Count < 2) rows = [];
                }

                foreach (var (p0, q0, p1, q1) in rows)
                {
                    double mr = PipelineOps.MathV1Margin * System.Math.Max(q1 - q0, 4);
                    MathV1Read rr = MathV1.Read(Cut(gray, ia_ + p0 - mr, ib + q0 - mr, ia_ + p1 + mr, ib + q1 + mr), InkOf);
                    rreads.Add((rr.Latex, rr.Conf, (ia_ + p0, ib + q0, ia_ + p1, ib + q1)));
                }
            }

            bool useRows = false;
            var conn = new List<(int J, string W)>();
            double mrc = 0;
            if (rreads.Count > 0)
            {
                for (int j = 0; j < rreads.Count; j++)
                {
                    string wd = PipelineOps.StripChars(TextWrap.Replace(rreads[j].L ?? "", "$2"), " .,");
                    if (ConnWord.IsMatch(wd) && !MathV1.MathContent(rreads[j].L ?? "")) conn.Add((j, wd));
                }

                var cj = conn.Select(c => c.J).ToHashSet();
                var eq = rreads.Where((_, j) => !cj.Contains(j)).ToList();
                bool okRows = eq.Count >= 1 && eq.All(r => !string.IsNullOrEmpty(r.L) && MathV1.MathContent(r.L));
                mrc = eq.Count > 0 ? PyDouble.Mean(eq.Select(r => r.C).ToArray()) : 0.0;
                useRows = okRows && mrc >= PipelineOps.MathV1Conf && (mrc >= conf || string.IsNullOrEmpty(latex) || conf < PipelineOps.MathV1Conf);
            }

            if (useRows)
            {
                used.UnionWith(body);
                var cw = conn.ToDictionary(c => c.J, c => c.W);
                var parts = rreads.Select((r, j) => cw.TryGetValue(j, out string? w) ? "\\text{" + w + "}" : r.L);
                float[] bx = [(float)x0, (float)y0, (float)x1, (float)y1];
                string t_ = "$$\\begin{array}{l}" + string.Join(" \\\\ ", parts) + "\\end{array}$$";
                nw.Add(new Seg
                {
                    Text = t_, Box = bx, Size = size != 0 ? size : y1 - y0, Source = "ocr", Conf = mrc,
                    Words = [new Word(Box.Copy(bx), t_)], Line = 30_000 + nw.Count,
                });
                continue;
            }

            if (string.IsNullOrEmpty(latex) || conf < PipelineOps.MathV1Conf) continue;
            if (!MathV1.MathContent(latex)) continue;
            used.UnionWith(body);
            float[] bx2 = [(float)x0, (float)y0, (float)x1, (float)y1];
            string t2 = "$$" + latex + "$$";
            nw.Add(new Seg
            {
                Text = t2, Box = bx2, Size = size != 0 ? size : y1 - y0, Source = "ocr", Conf = conf,
                Words = [new Word(Box.Copy(bx2), t2)], Line = 30_000 + nw.Count,
            });
        }

        if (_inl is not null) _inl.Disp = [.. nw.Select(sg => sg.Box)];
        if (nw.Count == 0) return segs;
        return [.. segs.Where((_, k) => !used.Contains(k)), .. nw];
    }

    /// <summary>
    /// <c>_inline_after_layout</c>: the formula detector's inline boxes read by the crop reader and spliced into OCR lines
    /// of text / list / footnote blocks as $latex$ (the covered words replaced), decided by the learned gate.
    /// </summary>
    private void InlineAfterLayout(GrayImage gray, List<Seg> segs, List<Block> blocks)
    {
        InlineState p = _inl!;
        _inl = null;
        var okSeg = blocks.Where(bl => PipelineOps.InlBlocks.Contains(bl.Label)).SelectMany(bl => bl.Segs).ToHashSet();
        List<float[]> disp = p.Disp;
        var cover = p.LayerCover;
        int cues = segs.Where(sg => sg.Source == "ocr").Sum(sg => sg.Text.EnumerateRunes().Count(r => MathRules.MathCues.Contains(r.Value)));
        if (disp.Count == 0 && cues < PipelineOps.InlCues) return;
        int nBox = p.Boxes.Count;
        IReadOnlySet<string>? lex = Lex;
        int H = gray.Height, W = gray.Width;
        foreach (FormulaBox fb in p.Boxes.OrderBy(z => -z.Score))
        {
            double x0 = System.Math.Max(0.0, fb.X0), y0 = System.Math.Max(0.0, fb.Y0), x1 = System.Math.Min(W, fb.X1), y1 = System.Math.Min(H, fb.Y1);
            if (x1 - x0 < 4 || y1 - y0 < 4) continue;
            if (disp.Any(d => System.Math.Min(x1, d[2]) - System.Math.Max(x0, d[0]) > 0 && System.Math.Min(y1, d[3]) - System.Math.Max(y0, d[1]) > 0)) continue;
            if (cover is not null && cover(x0, y0, x1, y1)) continue;
            double cy = (y0 + y1) / 2;
            int host = -1;
            for (int k = 0; k < segs.Count; k++)
            {
                Seg s = segs[k];
                if (s.Source != "ocr" || s.Words.Count == 0 || s.Text.Contains("$$", StringComparison.Ordinal)) continue;
                float[] b = s.Box;
                if (b[1] <= cy && cy <= b[3] && System.Math.Min(x1, b[2]) - System.Math.Max(x0, b[0]) > 0)
                {
                    host = k;
                    break;
                }
            }

            if (host < 0 || !okSeg.Contains(host)) continue;
            Seg sg = segs[host];
            List<int> idx = [.. Enumerable.Range(0, sg.Words.Count).Where(j =>
            {
                double c = ((double)sg.Words[j].Box[0] + sg.Words[j].Box[2]) / 2;
                return x0 - 2 <= c && c <= x1 + 2;
            })];
            if (idx.Count == 0 || !idx.SequenceEqual(Enumerable.Range(idx[0], idx[^1] - idx[0] + 1))) continue;
            List<string> covered = [.. idx.Select(j => sg.Words[j].Text)];
            if (covered.Any(w => w.Contains('$'))) continue;
            if (covered.Any(w => PipelineOps.CjkShare(w) > 0)) continue;
            List<string> core = [.. covered.Select(w => PipelineOps.StripChars(w, ".,;:!?'\"()[]\u2018\u2019\u201c\u201d"))];
            bool lexall = lex is not null && core.Count > 0
                          && core.All(c => PipelineOps.Len(c) >= 2 && PyUnicode.IsAlpha(c) && lex.Contains(Render.PyLower(c)));
            if (InlGate is null && lex is not null && sg.Conf >= PipelineOps.InlLConf && lexall) continue;
            double m = PipelineOps.MathV1Margin * System.Math.Max(y1 - y0, 4.0);
            GrayImage crop = Cut(gray, x0 - m, y0 - m, x1 + m, y1 + m);
            if (crop.Width * crop.Height < 64) continue;
            MathV1Read r = MathV1!.Read(crop, InkOf);
            string latex = r.Latex ?? "";
            if (InlGate is not null)
            {
                double[] fv = MathRules.InlFeats(fb.Score, r.Conf, latex, covered, core, lexall, sg, idx, nBox, disp.Count, cues, x0, y0, x1, y1);
                if (latex.Length == 0 || InlGate.Score(fv) < InlGate.Thr) continue;
            }
            else
            {
                if (latex.Length == 0 || r.Conf < PipelineOps.InlConf) continue;
                if (!MathV1.MathContent(latex) || MathRules.InlinePlain(latex) || !MathRules.InlStruct.IsMatch(latex)) continue;
            }

            var wb = idx.Select(j => sg.Words[j].Box).ToList();
            float[] ub = [wb.Min(b => b[0]), wb.Min(b => b[1]), wb.Max(b => b[2]), wb.Max(b => b[3])];
            string tail = sg.Words[idx[^1]].Text;
            string punct = tail.Length > 0 && ",.;:".Contains(tail[^1]) && !latex.TrimEnd().EndsWith(tail[^1]) ? tail[^1].ToString() : "";
            sg.Words = [.. sg.Words.Take(idx[0]), new Word(ub, "$" + latex + "$" + punct), .. sg.Words.Skip(idx[^1] + 1)];
            sg.Text = string.Join(" ", sg.Words.Where(w => w.Text.Length > 0).Select(w => w.Text));
        }
    }
}
