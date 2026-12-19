using System.Diagnostics;
using System.Text;
using MynaOcr.Core;
using MynaOcr.Imaging;
using MynaOcr.Pipeline;

namespace MynaOcr;

public sealed partial class Converter
{
    private static readonly HashSet<string> CipherOdd = [.. "{}[]`^~_|\\$@#*<>".Select(c => c.ToString())];

    /// <summary>
    /// <c>page_from_pdf(pdf, index)</c>: page <paramref name="index"/> of an open document: from its text layer when usable
    /// (with OCR of the image areas and outline text: "hybrid"), else by OCR of the rendered page.
    /// </summary>
    public Page PageFromPdf(Pdf.PdfDocument pdf, int index)
    {
        long t0 = Stopwatch.GetTimestamp();
        RenderedPage pg = PdfPage.LoadPage(pdf, index, PipelineOps.Dpi);
        return PageFromLoaded(pg, Ms(t0));
    }

    /// <summary>The part of <see cref="PageFromPdf"/> after the page is loaded (no pdfium calls), so that pages loaded
    /// one after another can be read concurrently.</summary>
    internal Page PageFromLoaded(RenderedPage pg, double loadMs)
    {
        _inl = null;
        var t = new Dictionary<string, double>();
        long t0;
        _pageSize = pg.PageSize;
        t["load_ms"] = loadMs;
        GrayImage gray = pg.Gray;
        _lastImage = gray;
        Chars ch = pg.Chars;
        if (ch.Font.Count > 0) LayerFixes.CmexDelimiters(ch);
        foreach (int i in LayerFixes.OverlayDups(ch)) ch.Invisible[i] = true;
        LayerFixes.LayerGlyphFixes(ch);
        _pageMathy = ch.Font.Count > 0 && ch.Font.Distinct().Any(f => PdfPage.MathFont.IsMatch(f ?? ""));
        LayerFixes.PuaSymbols(ch);
        LayerFixes.LigatureCodes(ch);
        ch.InkSp = LayerFixes.InkArtefactSpaces(ch, gray);
        List<int> vis = [.. Enumerable.Range(0, ch.Count).Where(i => !ch.Invisible[i] && !PyUnicode.IsSpace(ch.Text[i]))];
        HashSet<string> cipher = vis.Count > 0 ? CipherFonts(gray, ch) : [];
        if (cipher.Count > 0)
        {
            t["cipher_fonts"] = cipher.Count;
            for (int i = 0; i < ch.Count; i++)
                if (cipher.Contains(ch.Font[i])) ch.Invisible[i] = true;
            vis = [.. vis.Where(i => !cipher.Contains(ch.Font[i]))];
        }

        if (!LayerUsable(ch, vis)) return PageFromImage(gray, t);
        int k = LayerFixes.UprightTurn(ch, vis);
        if (k != 0 && pg.ImageArea >= PipelineOps.StampImage && vis.Count < PipelineOps.StampChars) return PageFromImage(gray, t);
        int H0 = gray.Height, W0 = gray.Width;
        if (k != 0)
        {
            pg = PdfPage.Turn(pg, k);
            (gray, ch) = (pg.Gray, pg.Chars);
        }

        Routing.PageTypePrediction? type = ClassifyUpright(gray, t);
        t0 = Stopwatch.GetTimestamp();
        List<TextLines.Segment> tsegs = TextLines.Segments(TextLines.Words(ch));
        LayerFixes.DroppedLigatures(tsegs, ch);
        Splice(gray, ch, tsegs);
        if (k == 0 && (pg.Checkboxes.Count > 0 || PipelineOps.HasBoxGlyph(ch)))
        {
            var plan = PipelineOps.CheckboxTokens(tsegs, ch, pg.Checkboxes);
            PipelineOps.CbPreLayout(tsegs, plan, ch);
        }

        List<Seg> segs = [.. tsegs.Select(LayerFixes.FromText)];
        t["layer_ms"] = Ms(t0);
        string source = "text";
        bool outline = k == 0 && pg.ImageArea < PipelineOps.ImageAreaOcr && PipelineOps.OutlineText(gray, ch, vis, pg);
        outline = outline || (cipher.Count > 0 && k == 0);
        if (outline) t["outline_ocr"] = 1;
        if (pg.ImageArea >= PipelineOps.ImageAreaOcr || outline)
        {
            t0 = Stopwatch.GetTimestamp();
            var cx = new float[vis.Count];
            var cy = new float[vis.Count];
            for (int j = 0; j < vis.Count; j++)
            {
                float[] b = ch.Tight[vis[j]];
                cx[j] = (b[0] + b[2]) / 2;
                cy[j] = (b[1] + b[3]) / 2;
            }

            bool Covered(double bx0, double by0, double bx1, double by1)
            {
                float x0 = (float)bx0, y0 = (float)by0, x1 = (float)bx1, y1 = (float)by1;
                for (int j = 0; j < cx.Length; j++)
                    if (cx[j] >= x0 && cx[j] <= x1 && cy[j] >= y0 && cy[j] <= y1) return true;
                return false;
            }

            List<Line>? lines = null;
            if (k == 0 && pg.ImageBox is { } ib && !outline)
            {
                int Hp = gray.Height, Wp = gray.Width;
                double pad = 0.02 * System.Math.Max(Hp, Wp);
                double[] box = [ib[0] - pad, ib[1] - pad, ib[2] + pad, ib[3] + pad];
                if ((System.Math.Min(Wp, box[2]) - System.Math.Max(0, box[0])) * (System.Math.Min(Hp, box[3]) - System.Math.Max(0, box[1]))
                    < PipelineOps.HybCrop * Wp * Hp)
                    lines = Det.Region(gray, box);
            }

            List<Seg> extra = OcrSegments(gray, b => Covered(b[0], b[1], b[2], b[3]), lines);
            if (extra.Count > 0)
            {
                segs.AddRange(extra);
                source = "hybrid";
                if (MathV1 is not null && k == 0)
                {
                    long t1 = Stopwatch.GetTimestamp();
                    segs = ScanMathV1(gray, segs, Covered);
                    t["math_ms"] = Ms(t1);
                }
            }

            t["ocr_ms"] = Ms(t0);
        }

        int side = LayerFixes.SideTurn(ch, vis);
        Page page;
        if (side != 0)
        {
            page = TwoFrames(pg, segs, side, source, t);
        }
        else
        {
            page = Finish(gray, segs, source, t, pg);
            if (k == 0 && pg.ImageBoxes.Count > 0) PipelineOps.ImageFigures(page, pg.ImageBoxes);
        }

        page.Type = type;
        if (k == 0 && pg.Rotation == 0) page.ShrikeRaw = ch.ShrikeRaw;
        if (k != 0)
        {
            PipelineOps.TurnBack(page, k, W0, H0);
        }
        else if (ch.Font.Count > 0)
        {
            float[][] mi = [.. Enumerable.Range(0, ch.Count).Where(i => LayerFixes.IsMathFont(ch.Font[i]) && !PyUnicode.IsSpace(ch.Text[i]))
                .Select(i => ch.Tight[i].Take(4).ToArray())];
            if (mi.Length > 0) page.MathBoxes = mi;
        }

        return page;
    }

    /// <summary><c>_layer_usable</c>: the text layer is read as it is (enough visible characters, few bad ones, not a
    /// broken Indic layer).</summary>
    private bool LayerUsable(Chars ch, List<int> vis)
    {
        int bad = vis.Count(i => PipelineOps.BadChar(ch.Text[i])) + ch.Unmapped;
        if (Math is not null && ch.UnmappedMath != 0)
        {
            bool fnt = ch.Font.Count > 0;
            bad = vis.Count(i => PipelineOps.BadChar(ch.Text[i]) && !(fnt && PdfPage.MathFont.IsMatch(ch.Font[i] ?? "")))
                  + ch.Unmapped - ch.UnmappedMath;
        }

        bool usable = vis.Count >= PipelineOps.MinLayerChars && bad <= PipelineOps.MaxBadShare * System.Math.Max(vis.Count, 1);
        if (usable && bad >= PipelineOps.IndicBad * System.Math.Max(vis.Count, 1))
        {
            int ind = vis.Count(i => ch.Text[i].Length > 0 && ch.Text[i][0] >= 0x0900 && ch.Text[i][0] <= 0x0DFF);
            usable = ind < PipelineOps.IndicShare * vis.Count;
        }

        return usable;
    }

    /// <summary>
    /// <c>_two_frames</c>: a text page with a sizeable part running quarter <paramref name="q"/>: each part laid out in its
    /// own upright frame, the sideways part's blocks mapped back, all blocks ordered together.
    /// </summary>
    private Page TwoFrames(RenderedPage pg, List<Seg> segs, int q, string source, Dictionary<string, double> t)
    {
        int H = pg.Gray.Height, W = pg.Gray.Width;
        List<Seg> main = [.. segs.Where(s => s.Quarter != q)];
        List<Block> blocks = Blocks(pg.Gray, main, t, pg);
        global::MynaOcr.Tables.PageTableEvidence? pte = _frameTables;
        RenderedPage ps = PdfPage.Turn(pg, q);
        int Hs = ps.Gray.Height, Ws = ps.Gray.Width;
        List<Seg> side = [.. TextLines.Segments(TextLines.Words(ps.Chars)).Where(s => s.Quarter == 0).Select(LayerFixes.FromText)];
        List<Block> sblocks = Blocks(ps.Gray, side, t, ps);
        if (_frameTables is { } ste) pte = global::MynaOcr.Tables.PageTableEvidence.Combine(pte, ste);
        int back = (4 - q) % 4;
        foreach (Seg s in side)
        {
            s.Box = PdfPage.TurnBox(s.Box, back, Ws, Hs);
            s.Words = [.. s.Words.Select(w => new Word(PdfPage.TurnBox(w.Box, back, Ws, Hs), w.Text))];
            s.WLoose = [];
            s.Quarter = q;
        }

        int n = main.Count;
        foreach (Block b in sblocks)
        {
            b.Box = PdfPage.TurnBox(b.Box, back, Ws, Hs);
            b.Segs = [.. b.Segs.Select(i => n + i)];
        }

        Page two = Assemble(W, H, [.. main, .. side], [.. blocks, .. sblocks], source, t);
        two.TableEvidence = pte;
        return two;
    }

    /// <summary>The crop of a text-layer line for re-reading (a level centre line from x0 to x1 at cy, height h).</summary>
    private (Crop.Geo Geo, IHiCrop? Hi) LayerCrop(GrayImage gray, double x0, double cy, double x1, double h)
    {
        var (geo, hi) = Crop.CropLineGeoHi(gray, [(float)x0, (float)cy, (float)x1, (float)cy], h, RecHi > 0 ? RecHi : Crop.Height, _crop);
        return (geo, RecHi > 0 ? new HiOf(hi) : null);
    }

    private List<Reading> ReadLayerCrops(List<(Crop.Geo Geo, IHiCrop? Hi)> geo) =>
        RecHi > 0 ? Rec([.. geo.Select(g => Ink(g.Geo.Crop))], [.. geo.Select(g => g.Hi!)]) : Rec([.. geo.Select(g => Ink(g.Geo.Crop))]);

    /// <summary>
    /// <c>_splice</c>: unmapped glyphs (pdfium '\x00', private use, replacement character) of upright text segments
    /// replaced in place by the recognizer's reading. Math-font glyphs are left to the math reader.
    /// </summary>
    private void Splice(GrayImage gray, Chars ch, List<TextLines.Segment> tsegs)
    {
        List<string> fnt = ch.Font;
        bool MFont(int i) => fnt.Count > 0 && PdfPage.MathFont.IsMatch(fnt[i] ?? "");
        var todo = new List<(TextLines.Segment S, List<int> Ids)>();
        foreach (var s in tsegs)
        {
            if (s.Quarter != 0) continue;
            List<int> ids = [.. s.Words.SelectMany(w => w.Chars)];
            if (ids.Any(i => PipelineOps.Unmapped(ch.Text[i]) && !MFont(i)))
            {
                todo.Add((s, ids));
            }
            else if (ids.Any(i => ch.Text[i] == "\x00"))
            {
                foreach (var w in s.Words)
                    if (w.Text.Contains('\x00')) w.Text = w.Text.Replace("\x00", "");
                s.Text = string.Join(" ", s.Words.Where(w => w.Text.Length > 0).Select(w => w.Text));
            }
        }

        if (todo.Count == 0) return;
        var geo = new List<(Crop.Geo Geo, IHiCrop? Hi)>();
        foreach (var (s, _) in todo)
        {
            double x0 = s.Loose[0], y0 = s.Loose[1], x1 = s.Loose[2], y1 = s.Loose[3];
            double cy = (y0 + y1) / 2, H = System.Math.Max(y1 - y0, 2.0);
            x0 = System.Math.Max(0.0, x0 - H);
            x1 = System.Math.Min(gray.Width - 1, x1 + H);
            geo.Add(LayerCrop(gray, x0, cy, x1, H));
        }

        List<Reading> reads = ReadLayerCrops(geo);
        for (int q = 0; q < todo.Count; q++)
        {
            var (s, ids) = todo[q];
            var (_, gx0, sx) = geo[q].Geo;
            Reading rd = reads[q];
            int[] text = Py.CodePoints(rd.Text ?? "");
            double[] px = [.. rd.Xs.Select(x => gx0 + x * sx)];
            List<int> good = [.. ids.Where(i => !PipelineOps.Unmapped(ch.Text[i]))];
            var repl = new Dictionary<int, string>();
            var used = new HashSet<int>();
            foreach (int i in ids)
            {
                if (!PipelineOps.Unmapped(ch.Text[i])) continue;
                if (MFont(i))
                {
                    repl[i] = ch.Text[i] == "\x00" ? "" : ch.Text[i];
                    continue;
                }

                double c = ((double)ch.Tight[i][0] + ch.Tight[i][2]) / 2;
                double H = s.Loose[3] - s.Loose[1];
                var ls = good.Where(g => ch.Tight[g][2] <= c).Select(g => (double)ch.Tight[g][2]).ToList();
                double left = ls.Count > 0 ? ls.Max() : ch.Tight[i][0] - H;
                var rs = good.Where(g => ch.Tight[g][0] >= c).Select(g => (double)ch.Tight[g][0]).ToList();
                double right = rs.Count > 0 ? rs.Min() : ch.Tight[i][2] + H;
                List<int> take = [.. Enumerable.Range(0, px.Length).Where(kk => left < px[kk] && px[kk] < right && !used.Contains(kk)
                                                                                && !PyUnicode.IsSpace(text[kk]))];
                used.UnionWith(take);
                repl[i] = Py.FromCodePoints(take.Select(kk => text[kk]));
            }

            foreach (var w in s.Words)
                if (w.Chars.Any(repl.ContainsKey))
                    w.Text = string.Concat(w.Chars.Select(i => repl.TryGetValue(i, out string? r) ? r : ch.Text[i]));
            s.Text = string.Join(" ", s.Words.Where(w => w.Text.Length > 0).Select(w => w.Text));
        }
    }

    /// <summary>
    /// <c>_cipher_fonts</c>: fonts whose layer text is a cipher (a wrong ToUnicode): a screen on odd symbols, then up to 8
    /// of the font's segments OCR'd and compared with the layer (median disagreement &gt; CIPHER_CER). Zawgyi fonts always.
    /// </summary>
    private HashSet<string> CipherFonts(GrayImage gray, Chars ch)
    {
        if (ch.Font.Count == 0 || Render.Vocab is not { Count: > 0 } vocab || _pageMathy) return [];
        var cnt = new Dictionary<string, int>();
        var order = new List<string>();
        var odd = new Dictionary<string, int>();
        for (int i = 0; i < ch.Count; i++)
        {
            string c = ch.Text[i];
            if (ch.Invisible[i] || PyUnicode.IsSpace(c) || string.IsNullOrEmpty(ch.Font[i])) continue;
            string f = ch.Font[i];
            if (LayerFixes.IsMathFont(f) || MathRead.IsTexTextFont(f)) continue;
            if (!cnt.ContainsKey(f)) order.Add(f);
            cnt[f] = cnt.GetValueOrDefault(f) + 1;
            int o = c.Length > 0 ? char.ConvertToUtf32(c, 0) : 0;
            if (CipherOdd.Contains(c) || (o >= 0x00A0 && o <= 0x00BF) || c is "\u00de" or "\u00fe" or "\u00d0" or "\u00f0" or "\u00ff")
                odd[f] = odd.GetValueOrDefault(f) + 1;
        }

        var sus = order.Where(f => cnt[f] >= 20 && odd.GetValueOrDefault(f) >= 0.03 * cnt[f]).ToHashSet();
        var zaw = order.Where(f => Render.PyLower(f).Contains("zawgyi", StringComparison.Ordinal)).ToHashSet();
        if (sus.Count == 0) return zaw;
        var words = TextLines.Words(ch).Where(w => w.Quarter == 0 && w.Chars.Count > 0 && !ch.Invisible[w.Chars[0]]
                                                    && sus.Contains(ch.Font[w.Chars[0]])).ToList();
        var byf = new Dictionary<string, List<TextLines.Word>>();
        var forder = new List<string>();
        foreach (var w in words)
        {
            string f = ch.Font[w.Chars[0]];
            if (string.IsNullOrEmpty(f) || LayerFixes.IsMathFont(f)) continue;
            if (!byf.TryGetValue(f, out var l))
            {
                byf[f] = l = [];
                forder.Add(f);
            }

            l.Add(w);
        }

        var bad = new HashSet<string>();
        foreach (string f in forder)
        {
            List<TextLines.Word> cand = [.. byf[f].Where(w => PipelineOps.Len(w.Text) >= 3)];
            if (cand.Count < 6) continue;
            string txt = string.Concat(cand.Select(w => w.Text));
            int[] tcp = Py.CodePoints(txt);
            if (tcp.Count(c => c < 0x250) < 0.7 * tcp.Length) continue;
            List<string> alpha = [.. cand.Select(w => PipelineOps.StripChars(w.Text, ".,;:()[]\"'!?")).Where(a => PipelineOps.Len(a) >= 3 && PyUnicode.IsAlpha(a))];
            double hit = alpha.Count(a => vocab.Contains(Render.PyLower(a))) / (double)System.Math.Max(alpha.Count, 1);
            double weird = cand.Count(w => w.Text.EnumerateRunes().Any(r => PyUnicode.IsAlpha(r.Value))
                                           && PipelineOps.StripChars(w.Text, ".,;:()").EnumerateRunes().Count(r => !PyUnicode.IsAlnum(r.Value)) >= 1)
                           / (double)cand.Count;
            if (hit >= 0.3 && weird < 0.3) continue;
            List<TextLines.Segment> segs = [.. TextLines.Segments(cand).Where(s => PipelineOps.Len(s.Text) >= 6).Take(8)];
            if (segs.Count < 3) continue;
            var geo = new List<(Crop.Geo Geo, IHiCrop? Hi)>();
            foreach (var s in segs)
            {
                double x0 = s.Loose[0], y0 = s.Loose[1], x1 = s.Loose[2], y1 = s.Loose[3];
                double cy = (y0 + y1) / 2, H = System.Math.Max(y1 - y0, 2.0);
                geo.Add(LayerCrop(gray, System.Math.Max(0.0, x0 - 0.3 * H), cy, x1 + 0.3 * H, H));
            }

            List<Reading> reads = ReadLayerCrops(geo);
            var cer = reads.Zip(segs, (r, s) => 1.0 - Ratio((r.Text ?? "").Replace(" ", ""), s.Text.Replace(" ", ""))).Order().ToList();
            if (cer[cer.Count / 2] > PipelineOps.CipherCer) bad.Add(f);
        }

        bad.UnionWith(zaw);
        return bad;
    }

    /// <summary><c>difflib.SequenceMatcher(None, a, b).ratio()</c> on code points (autojunk on, as Python's default).</summary>
    private static double Ratio(string a, string b)
    {
        string[] A = [.. a.EnumerateRunes().Select(r => r.ToString())], B = [.. b.EnumerateRunes().Select(r => r.ToString())];
        if (A.Length + B.Length == 0) return 1.0;
        var sm = new SequenceMatcher(A, B, autojunk: true);
        int m = sm.GetMatchingBlocks().Sum(x => x.K);
        return 2.0 * m / (A.Length + B.Length);
    }
}
