using System.Diagnostics;
using MynaOcr.Core;
using MynaOcr.Imaging;
using MynaOcr.Pipeline;
using MynaOcr.Onnx;

namespace MynaOcr;

public sealed partial class Converter
{
    /// <summary>A crop for the recognizers (no copy).</summary>
    internal static InkCrop Ink(FloatImage f) => new(f.Width, f.Height, f.Data);

    private sealed class HiOf(LazyHi h) : IHiCrop
    {
        private InkCrop? _v;
        public InkCrop Get() => _v ??= Ink(h.Get());
    }

    private sealed class TallOf(LazyCrop c) : IHiCrop
    {
        private InkCrop? _v;
        public InkCrop Get() => _v ??= Ink(c.Get());
    }

    /// <summary><c>self.rec(crops, hi=...)</c>.</summary>
    private List<Reading> Rec(IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi = null) =>
        Routed is not null ? Routed.Read(crops, hi) : Plain!.Read(crops);

    private (float[] Centre, double H) LineGeometry(float[] c, double h) =>
        Routed is not null ? Routed.LineGeometry(c, h) : Plain!.LineGeometry(c, h);

    /// <summary>The crops of lines given by (centre, H) (and their taller versions for the group models).</summary>
    private (List<Crop.Geo> Geo, List<LazyHi>? Hi) CutLines(GrayImage gray, IReadOnlyList<(float[] Centre, double H)> cH)
    {
        if (RecHi > 0)
        {
            var gh = Crop.Map(cH.Count, _crop, (i, st) => Crop.CropLineGeoHi(gray, cH[i].Centre, cH[i].H, RecHi, st));
            return ([.. gh.Select(g => g.Geo)], [.. gh.Select(g => g.Hi)]);
        }

        return ([.. Crop.Map(cH.Count, _crop, (i, st) => Crop.CropLineGeo(gray, cH[i].Centre, cH[i].H, st))], null);
    }

    /// <summary>Reads cut lines (the group experts' taller strips cut on demand).</summary>
    private List<Reading> ReadCut(GrayImage gray, IReadOnlyList<(float[] Centre, double H)> cH, List<Crop.Geo> geo, List<LazyHi>? hi)
    {
        if (hi is null) return Rec([.. geo.Select(g => Ink(g.Crop))]);
        if (Routed is not null)
            Routed.Tall = [.. cH.Select(x => (IHiCrop)new TallOf(Crop.TallHi(gray, x.Centre, x.H * PipelineOps.TallMul, RecHi, _crop)))];
        try
        {
            return Rec([.. geo.Select(g => Ink(g.Crop))], [.. hi.Select(h => (IHiCrop)new HiOf(h))]);
        }
        finally
        {
            if (Routed is not null) Routed.Tall = null;
        }
    }

    /// <summary>
    /// <c>ocr_segments(gray, skip, lines)</c>: detector + recognizer. <paramref name="skip"/>(box) true leaves a line out
    /// (already read from the layer); <paramref name="lines"/>: the detector's lines for this image when already found.
    /// </summary>
    public List<Seg> OcrSegments(GrayImage gray, Func<float[], bool>? skip = null, List<Line>? lines = null)
    {
        lines ??= Det.Run(gray);
        lines = Detect.SplitGutters(gray, lines);
        lines = Detect.SplitAligned(gray, lines);
        lines = Detect.SplitChannels(gray, lines);
        if (skip is not null) lines = [.. lines.Where(ln => !skip(ln.Box))];
        if (lines.Count == 0) return [];
        List<(float[] Centre, double H)> cH = Refine is not null
            ? Refine.Run(gray, [.. lines.Select(ln => (ln.Centre, ln.H))], _crop)
            : [.. lines.Select(ln => LineGeometry(ln.Centre, ln.H))];
        _crop.CandLog.Clear();
        var (geo, hiCrops) = CutLines(gray, cH);
        List<bool>? cands = _crop.CandLog.Count == cH.Count ? [.. _crop.CandLog] : null;
        List<Reading> reads = ReadCut(gray, cH, geo, hiCrops);
        List<string?> srcs = Routed is { LastSrc.Count: > 0 } ? [.. Routed.LastSrc] : [.. Enumerable.Repeat<string?>(null, reads.Count)];
        if (srcs.Count != reads.Count) srcs = [.. Enumerable.Repeat<string?>(null, reads.Count)];
        Dictionary<int, Reading> alts = Routed is not null ? new(Routed.LastAlt) : [];
        if (reads.Count > 0) (reads, srcs, alts, geo) = DualPolarity(gray, cH, reads, srcs, alts, geo, cands);
        var out_ = new List<Seg>();
        for (int k = 0; k < lines.Count; k++)
        {
            Line ln = lines[k];
            var (_, x0, sx) = geo[k];
            Reading rd = reads[k];
            string text = string.IsNullOrEmpty(rd.Text) ? "" : PyUnicode.Strip(rd.Text);
            if (text.Length == 0 || rd.Conf < PipelineOps.MinConf) continue;
            bool ideo = text.EnumerateRunes().Any(r => PipelineOps.Ideograph(r.Value));
            var seg = new Seg
            {
                Text = text, Box = Box.Copy(ln.Box), Size = ln.H, Source = "ocr", Conf = rd.Conf,
                Words = PipelineOps.OcrWords(text, rd.Xs, x0, sx, ln.Box),
                WSpaced = ideo ? PipelineOps.OcrWords(text, rd.Xs, x0, sx, ln.Box, ideographs: false) : null,
                Line = 10_000 + k, Hw = srcs[k] == "H",
            };
            out_.Add(seg);
            if (alts.TryGetValue(k, out Reading? alt) && !string.IsNullOrEmpty(alt.Text) && PyUnicode.Strip(alt.Text).Length > 0)
            {
                string at = PyUnicode.Strip(alt.Text);
                seg.Alt = (at, PipelineOps.OcrWords(at, alt.Xs, x0, sx, ln.Box));
                seg.AltConf = alt.Conf;
            }
        }

        return out_;
    }

    /// <summary>
    /// <c>_dual_polarity</c>: lines whose strip may be light type on a textured mid ground are read again with the strip
    /// flipped; the flipped reading is kept when its confidence beats the first by DUALPOL_GAIN.
    /// </summary>
    private (List<Reading>, List<string?>, Dictionary<int, Reading>, List<Crop.Geo>) DualPolarity(GrayImage gray,
        List<(float[] Centre, double H)> cH, List<Reading> reads, List<string?> srcs, Dictionary<int, Reading> alts, List<Crop.Geo> geo,
        List<bool>? cands)
    {
        var cand = new List<int>();
        if (cands is not null)
        {
            for (int k = 0; k < cands.Count; k++) if (cands[k]) cand.Add(k);
        }
        else
        {
            for (int k = 0; k < cH.Count; k++)
                if (Crop.DpCand(Crop.Straighten(gray, cH[k].Centre, cH[k].H))) cand.Add(k);
        }

        if (cand.Count == 0) return (reads, srcs, alts, geo);
        var keep = Routed is not null ? (Routed.LastSrc, Routed.LastAlt, Routed.LastHwp) : default;
        _crop.ForceFlip = true;
        List<Reading> r2;
        List<Crop.Geo> geo2;
        try
        {
            List<(float[] Centre, double H)> sub = [.. cand.Select(k => cH[k])];
            var (g2, h2) = CutLines(gray, sub);
            geo2 = g2;
            r2 = ReadCut(gray, sub, g2, h2);
        }
        finally
        {
            _crop.ForceFlip = false;
        }

        List<string?> s2 = Routed is { LastSrc.Count: > 0 } ? Routed.LastSrc : [.. Enumerable.Repeat<string?>(null, r2.Count)];
        Dictionary<int, Reading> a2 = Routed?.LastAlt ?? [];
        if (Routed is not null) (Routed.LastSrc, Routed.LastAlt, Routed.LastHwp) = keep;
        reads = [.. reads];
        geo = [.. geo];
        for (int j = 0; j < cand.Count; j++)
        {
            int k = cand[j];
            string? t1 = reads[k].Text, t2 = r2[j].Text;
            double c1 = reads[k].Conf, c2 = r2[j].Conf;
            bool t1ok = !string.IsNullOrEmpty(t1) && PyUnicode.Strip(t1).Length > 0;
            if (!string.IsNullOrEmpty(t2) && PyUnicode.Strip(t2).Length > 0 && c2 > (t1ok ? c1 : -1.0) + PipelineOps.DualPolGain)
            {
                reads[k] = r2[j];
                geo[k] = geo2[j];
                srcs[k] = j < s2.Count ? s2[j] : null;
                if (a2.TryGetValue(j, out Reading? a)) alts[k] = a;
                else alts.Remove(k);
            }
        }

        return (reads, srcs, alts, geo);
    }

    // ----------------------------------------------------------------- orientation

    /// <summary><c>_probe_crops</c>: crops of the start of up to ORIENT_LINES wide lines.</summary>
    private List<InkCrop> ProbeCrops(GrayImage gray, List<Line> lines)
    {
        List<Line> ls = [.. lines.OrderBy(ln => -(ln.Box[2] - ln.Box[0]))];
        if (ls.Count > PipelineOps.OrientLines)
        {
            ls = ls[(ls.Count / 10)..];
            List<Line> half = ls[..System.Math.Min(ls.Count, System.Math.Max(PipelineOps.OrientLines, ls.Count / 2))];
            int n = PipelineOps.OrientLines;
            double step = (half.Count - 1) / (double)(n - 1);
            ls = [.. Enumerable.Range(0, n).Select(i => half[(int)System.Math.Round(i == n - 1 ? half.Count - 1 : i * step, MidpointRounding.ToEven)])];
        }

        return [.. Crop.Map(ls.Count, _crop, (i, st) =>
        {
            var (c, h) = LineGeometry(ls[i].Centre, ls[i].H);
            return Ink(Crop.CropLineGeo(gray, c, h, st).Crop).Columns(0, PipelineOps.OrientCrop);
        })];
    }

    /// <summary>np.average(values, weights) in float64.</summary>
    private static double Average(IReadOnlyList<double> v, IReadOnlyList<double> w)
    {
        var p = new double[v.Count];
        for (int i = 0; i < p.Length; i++) p[i] = v[i] * w[i];
        return PyDouble.PairwiseSum(p) / PyDouble.PairwiseSum([.. w]);
    }

    /// <summary><c>_sample_conf</c>: mean recognizer confidence over the probe's crops, as they are and turned half a turn.</summary>
    private (double C0, double C2) SampleConf(GrayImage gray, List<Line> lines, double sure = 2.0)
    {
        if (lines.Count == 0) return (0.0, 0.0);
        List<InkCrop> crops = ProbeCrops(gray, lines);
        List<Reading> r0 = Rec(crops);
        double[] w = [.. r0.Select(r => (double)System.Math.Max(PipelineOps.Len(PyUnicode.Strip(r.Text ?? "")), 1))];
        double c0 = Average([.. r0.Select(r => r.Conf)], w);
        if (c0 >= sure) return (c0, -1.0);
        List<Reading> r2 = Rec([.. crops.Select(c => c.Rotate180())]);
        return (c0, Average([.. r2.Select(r => r.Conf)], w));
    }

    /// <summary><c>_sample_net</c>: (mean upright, mean upside-down probability) of the orientation net.</summary>
    private (double Up, double Down) SampleNet(GrayImage gray, List<Line> lines)
    {
        if (lines.Count == 0) return (0.0, 0.0);
        List<InkCrop> crops = ProbeCrops(gray, lines);
        int W = System.Math.Max(8, (int)System.Math.Ceiling(crops.Max(c => c.Width) / 8.0) * 8);
        int n = crops.Count;
        var x = new float[n * 32 * W];
        for (int i = 0; i < n; i++)
        {
            InkCrop c = crops[i];
            for (int y = 0; y < System.Math.Min(32, c.Height); y++) c.Row(y).CopyTo(x.AsSpan((i * 32 + y) * W, c.Width));
        }

        Tensor[] o = Onet!.Run(null, new Dictionary<string, Tensor>
        {
            ["x"] = Tensor.FromFloats(x, n, 1, 32, W),
            ["widths"] = Tensor.FromLongs([.. crops.Select(c => (long)c.Width)], n),
        });
        ReadOnlySpan<float> lg = o[0].Floats;
        int k = lg.Length / n;
        var p0 = new double[n];
        var p2 = new double[n];
        Span<float> e = stackalloc float[k];
        for (int i = 0; i < n; i++)
        {
            ReadOnlySpan<float> row = lg.Slice(i * k, k);
            float mx = row[0];
            for (int j = 1; j < k; j++) if (row[j] > mx || float.IsNaN(row[j])) mx = row[j];
            for (int j = 0; j < k; j++) e[j] = NpExp.Exp(row[j] - mx);
            float s = Py.PairwiseSum(e);
            p0[i] = e[0] / s;
            p2[i] = e[2] / s;
        }

        double[] w = [.. crops.Select(c => (double)c.Width)];
        return (Average(p0, w), Average(p2, w));
    }

    /// <summary>
    /// <c>orient(gray)</c>: (quarter turns counter-clockwise that bring a scanned page upright, the detector's lines on
    /// the page so turned or null).
    /// </summary>
    public (int K, List<Line>? Lines) Orient(GrayImage gray)
    {
        List<Line> lines0 = Det.Run(gray);
        double? u0 = null, d0 = null;
        if (Onet is not null)
        {
            var (u, d) = SampleNet(gray, lines0);
            (u0, d0) = (u, d);
            if (u >= PipelineOps.OnetSure) return (0, lines0);
        }

        var (c0, c2) = SampleConf(gray, lines0, PipelineOps.OrientSure);
        if (c0 >= PipelineOps.OrientSure) return (0, lines0);
        var conf = new Dictionary<int, double> { [0] = c0, [2] = c2 };
        List<Line>? lines1;
        static double RunLen(List<Line>? l) => l is null ? 0.0 : LayerFixes.RunLength([.. l.Select(x => (x.Box, x.H))]);
        if (RunLen(lines0) >= PipelineOps.OrientQSkip)
        {
            lines1 = null;
            conf[1] = conf[3] = 0.0;
        }
        else
        {
            GrayImage g1 = PdfPage.Rot90(gray, 1);
            lines1 = Det.Run(g1);
            (conf[1], conf[3]) = SampleConf(g1, lines1);
        }

        int best = 0;
        foreach (int key in new[] { 0, 2, 1, 3 }) if (conf[key] > conf[best]) best = key;
        if (best != 0 && (conf[best] < PipelineOps.OrientMin || conf[best] - c0 < PipelineOps.OrientMargin))
        {
            bool netDown = best == 2 && d0 is double dd && dd >= PipelineOps.OnetDown && u0 <= PipelineOps.OnetUp
                           && conf[2] >= PipelineOps.OrientMin && conf[2] - c0 >= PipelineOps.OnetMargin;
            if (!netDown) best = 0;
        }

        if (best % 2 == 1 && RunLen(lines1) <= RunLen(lines0)
            && !(conf[best] >= 0.85 && conf[best] - c0 >= PipelineOps.OrientQSure))
            best = 0;
        return (best, best == 0 ? lines0 : best == 1 ? lines1 : null);
    }

    // ----------------------------------------------------------------- scanned pages

    /// <summary><c>page_from_image(gray, t)</c>: a page image read by OCR (deskewed, turned upright).</summary>
    public Page PageFromImage(GrayImage gray, Dictionary<string, double>? t = null)
    {
        t ??= [];
        var (g, a) = PageOps.Deskew(gray);
        if (a != 0) t["deskew_deg"] = a;
        Page page = PageFromImageUpright(g, t);
        if (a != 0) PipelineOps.SkewBack(page, a);
        return page;
    }

    /// <summary><c>_page_from_image</c>: a page image read by OCR, turned upright first.</summary>
    private Page PageFromImageUpright(GrayImage gray, Dictionary<string, double> t)
    {
        _inl = null;
        long t0 = Stopwatch.GetTimestamp();
        var (k, lines) = Orient(gray);
        t["orient_ms"] = Ms(t0);
        int H0 = gray.Height, W0 = gray.Width;
        if (k != 0) gray = PdfPage.Rot90(gray, k);
        Routing.PageTypePrediction? type = ClassifyUpright(gray, t);
        t0 = Stopwatch.GetTimestamp();
        List<Seg> segs = OcrSegments(gray, lines: lines);
        t["ocr_ms"] = Ms(t0);
        if (MathV1 is not null && segs.Count > 0)
        {
            t0 = Stopwatch.GetTimestamp();
            segs = ScanMathV1(gray, segs);
            t["math_ms"] = Ms(t0);
        }

        Page page = Finish(gray, segs, "ocr", t);
        if (Options.SidewaysFallback) page = SidewaysPass(gray, page, t);
        if (k != 0) PipelineOps.TurnBack(page, k, W0, H0);
        page.Type = type;
        return page;
    }

    /// <summary>Not in Python: the page-type model's verdict on an upright page when <see cref="MynaOcrOptions.ClassifyPages"/>
    /// is on (timed as <c>type_ms</c>), else null.</summary>
    private Routing.PageTypePrediction? ClassifyUpright(GrayImage upright, Dictionary<string, double> t)
    {
        if (PageType is null) return null;
        long t0 = Stopwatch.GetTimestamp();
        Routing.PageTypePrediction p = PageType.Predict(upright);
        t["type_ms"] = Ms(t0);
        return p;
    }
}
