using System.Text;
using System.Text.RegularExpressions;
using NanoOcr.Core;
using NanoOcr.Imaging;
using NanoOcr.Pipeline;

namespace NanoOcr.Tables;

/// <summary>One OCR unit of a table block: its box (float32, page px), the segment it comes from and its word indices
/// (null: the whole segment).</summary>
public sealed record SlaNetUnit(float[] Box, int Seg, IReadOnlyList<int>? Words);

/// <summary>
/// The SLANet table stage (<see cref="NanoOcrOptions.SlaNet"/>): port of the prototype hook <c>tools/slanet/myna_slanet.py</c>
/// in its recommended configuration (NanoOCR's own table blocks, no fragment merge; crop padded by 0.5 median line heights;
/// segment pieces as OCR units; <c>match_aligned</c>; empty rows dropped; the gate). NanoOCR still decides which blocks are
/// tables and supplies the text; SLANet_plus supplies rows, columns, spans and a box per cell. Not Python's: nothing in
/// <c>myna_ocr/</c> does this.
/// </summary>
public static partial class SlaNetTables
{
    /// <summary><c>KEEP</c>: a gap of this many word heights between two words cuts a segment into pieces.</summary>
    public const double Keep = 0.7;

    /// <summary>The crop's padding, in median line heights of the block (<c>Hook.pad</c>).</summary>
    public const double Pad = 0.5;

    /// <summary>
    /// Every table block of a frame (label <c>table</c> with HTML) read by SLANet: the crop (padded by
    /// <see cref="Pad"/> median line heights), the structure, the cells filled with the block's segment pieces, empty
    /// rows dropped; the result replaces the block's HTML when <see cref="UseSlaNet"/> accepts it. Returns how many
    /// tables were read and how many replaced.
    /// </summary>
    public static (int Read, int Replaced) Apply(SlaNet net, GrayImage gray, List<Block> blocks, List<Seg> segs)
    {
        int read = 0, replaced = 0;
        foreach (Block bl in blocks)
        {
            if (bl.Label != "table" || string.IsNullOrEmpty(bl.Html)) continue;
            int[] rect = CropRect(gray.Width, gray.Height, bl, segs);
            SlaNetStructure st = net.Read(Crop(gray, rect));
            read++;
            TableEvidence? ev = bl.TableEvidence;
            if (ev is not null)
            {
                ev.SlaNetRead = true;
                ev.SlaNetTokens = st.Tokens.Count;
                ev.SlaNetTruncated = st.Truncated;
                ev.SlaNetScore = st.Score;
                ev.SlaNetMinScore = st.TokenScores.Count > 0 ? st.TokenScores.Min() : 0;
                ev.SlaNetLowShare = st.TokenScores.Count > 0 ? (double)st.TokenScores.Count(p => p < 0.9f) / st.TokenScores.Count : 0;
            }

            if (st.Boxes.Count == 0) continue;
            List<float[]> cells = [.. st.Boxes.Select(b => new[] { b[0] + rect[0], b[1] + rect[1], b[2] + rect[0], b[3] + rect[1] })];
            string h = Fill(st.Tokens, cells, segs, bl.Segs);
            if (ev is not null) ev.SlaNet = TableShapeInfo.Of(h);
            if (!UseSlaNet(bl.Html, h)) continue;
            if (ev is not null) ev.SlaNetReplaced = true;
            bl.Html = h;
            replaced++;
        }

        return (read, replaced);
    }

    /// <summary><c>Hook.read</c>'s crop: the block's box padded by <see cref="Pad"/> × the median height of its segments
    /// (10 px without segments), clipped to the frame; (x0, y0, x1, y1).</summary>
    public static int[] CropRect(int W, int H, Block bl, IReadOnlyList<Seg> segs)
    {
        double lh = bl.Segs.Count > 0 ? FastNp.Median(bl.Segs.Select(i => segs[i].Box[3] - segs[i].Box[1]).ToArray()) : 10.0;
        float p = (float)(Pad * lh);   // NEP 50: box (float32) - p (a Python float) is float32
        return
        [
            System.Math.Max(0, (int)(bl.Box[0] - p)), System.Math.Max(0, (int)(bl.Box[1] - p)),
            System.Math.Min(W, (int)MathF.Ceiling(bl.Box[2] + p)), System.Math.Min(H, (int)MathF.Ceiling(bl.Box[3] + p)),
        ];
    }

    private static GrayImage Crop(GrayImage g, int[] r)
    {
        int w = r[2] - r[0], h = r[3] - r[1];
        var c = new GrayImage(w, h);
        for (int y = 0; y < h; y++) g.Pixels.AsSpan((r[1] + y) * g.Width + r[0], w).CopyTo(c.Pixels.AsSpan(y * w, w));
        return c;
    }

    /// <summary><c>render</c>'s cell filling: the block's units matched into the cells (<see cref="SlaNetMatch.MatchAligned"/>),
    /// each cell's units in reading order, the HTML, empty rows dropped. <paramref name="cells"/> in page px.</summary>
    public static string Fill(IReadOnlyList<string> tokens, IReadOnlyList<float[]> cells, IReadOnlyList<Seg> segs, IReadOnlyList<int> ids)
    {
        List<SlaNetUnit> us = Units(segs, ids);
        var m = SlaNetMatch.MatchAligned(tokens, [.. cells.Select(ToDouble)], [.. us.Select(u => ToDouble(u.Box))]);
        foreach (int k in m.Keys.ToList()) m[k] = SlaNetMatch.ReadingOrder([.. m[k].Select(j => us[j].Box)], m[k]);
        return SlaNetMatch.DropEmptyRows(SlaNetMatch.Html(tokens, m, [.. us.Select(u => UnitText(segs, u))]));
    }

    private static double[] ToDouble(float[] b) => [b[0], b[1], b[2], b[3]];

    private static IEnumerable<Word> Inked(Seg s) => s.Words.Where(w => PyUnicode.Strip(w.Text).Length > 0);

    /// <summary>
    /// <c>units(segs, ids, "piece")</c>: each segment (space-split words, <c>_spaced</c>) cut into pieces at gaps of
    /// <see cref="Keep"/> × its leftmost word's height; a segment without inked words is one unit with its own box.
    /// </summary>
    public static List<SlaNetUnit> Units(IReadOnlyList<Seg> segs, IReadOnlyList<int> ids)
    {
        var out_ = new List<SlaNetUnit>();
        foreach (int i in ids)
        {
            Seg s = PipelineOps.Spaced(segs[i]);
            List<float[]> ws = [.. Inked(s).Select(w => w.Box)];
            if (ws.Count == 0)
            {
                out_.Add(new SlaNetUnit([s.Box[0], s.Box[1], s.Box[2], s.Box[3]], i, null));
                continue;
            }

            int[] order = [.. Enumerable.Range(0, ws.Count).OrderBy(k => ws[k][0])];
            double h = System.Math.Max((double)(ws[order[0]][3] - ws[order[0]][1]), 1.0);
            float gap = (float)(Keep * h);   // NEP 50: compared in float32
            var pieces = new List<List<int>>();
            List<int> cur = [order[0]];
            for (int k = 1; k < order.Length; k++)
            {
                int p = order[k - 1], q = order[k];
                if (ws[q][0] - ws[p][2] >= gap)
                {
                    pieces.Add(cur);
                    cur = [];
                }

                cur.Add(q);
            }

            pieces.Add(cur);
            foreach (List<int> pc in pieces)
                out_.Add(new SlaNetUnit([pc.Min(k => ws[k][0]), pc.Min(k => ws[k][1]), pc.Max(k => ws[k][2]), pc.Max(k => ws[k][3])], i, pc));
        }

        return out_;
    }

    /// <summary><c>unit_text</c>: the segment's text, or its pieces' words joined by spaces (none between two Han / kana
    /// words).</summary>
    public static string UnitText(IReadOnlyList<Seg> segs, SlaNetUnit u)
    {
        Seg s = PipelineOps.Spaced(segs[u.Seg]);
        if (u.Words is null) return s.Text;
        List<string> ws = [.. Inked(s).Select(w => w.Text)];
        var sb = new StringBuilder();
        foreach (int k in u.Words)
        {
            string w = ws[k];
            if (sb.Length > 0)
            {
                Rune last = Rune.GetRuneAt(sb.ToString(), LastRuneIndex(sb));
                if (!(PipelineOps.Han(last.Value) && PipelineOps.Han(Rune.GetRuneAt(w, 0).Value))) sb.Append(' ');
            }

            sb.Append(w);
        }

        return sb.ToString();
    }

    private static int LastRuneIndex(StringBuilder sb) => sb.Length >= 2 && char.IsLowSurrogate(sb[^1]) && char.IsHighSurrogate(sb[^2]) ? sb.Length - 2 : sb.Length - 1;

    /// <summary><c>table_shape</c>: (rows, columns, share of empty cells) of a table's HTML.</summary>
    public static (int Rows, int Columns, double Empty) TableShape(string h)
    {
        List<string> rows = [.. Row().Matches(h).Select(m => m.Groups[1].Value)];
        List<List<(string Attrs, string Text)>> cells = [.. rows.Select(r => Cell().Matches(r).Select(m => (m.Groups[1].Value, m.Groups[2].Value)).ToList())];
        int ncol = cells.Count == 0 ? 0 : cells.Max(r => r.Sum(c => Colspan().Match(c.Attrs) is { Success: true } m ? int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture) : 1));
        var all = cells.SelectMany(r => r).ToList();
        int empty = all.Count(c => PyUnicode.Strip(Tag().Replace(c.Text, "")).Length == 0);
        return (rows.Count, ncol, (double)empty / System.Math.Max(1, all.Count));
    }

    /// <summary><c>use_slanet</c>, the gate: SLANet's table replaces NanoOCR's unless it leaves clearly more cells empty
    /// (more than 10 points: its cells do not match the text, e.g. handwriting) or it has fewer columns than a NanoOCR
    /// table that looks complete (under 15% empty cells).</summary>
    public static bool UseSlaNet(string nanoHtml, string slHtml)
    {
        var (_, c1, e1) = TableShape(nanoHtml);
        var (_, c2, e2) = TableShape(slHtml);
        if (e2 > e1 + 0.10) return false;
        if (c2 < c1 && e1 < 0.15) return false;
        return true;
    }

    [GeneratedRegex("<tr>(.*?)</tr>", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    private static partial Regex Row();

    [GeneratedRegex("<t[dh]([^>]*)>(.*?)</t[dh]>", RegexOptions.Singleline | RegexOptions.CultureInvariant)]
    private static partial Regex Cell();

    [GeneratedRegex("colspan=\"(\\d+)\"", RegexOptions.CultureInvariant)]
    private static partial Regex Colspan();

    [GeneratedRegex("<[^>]+>", RegexOptions.CultureInvariant)]
    private static partial Regex Tag();
}
