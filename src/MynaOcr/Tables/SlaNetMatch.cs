using System.Text;
using System.Text.RegularExpressions;
using MynaOcr.Core;

namespace MynaOcr.Tables;

/// <summary>
/// Putting OCR text into SLANet's cells: port of the prototype <c>tools/slanet/slanet.py</c> (<c>match</c>,
/// <c>match_aligned</c>, <c>html</c>, <c>drop_empty_rows</c>, <c>cells_grid</c>, <c>reading_order</c>). <c>match</c> and
/// <c>html</c> are PaddleX's <c>match_table_and_ocr</c> / <c>get_html_result</c>; <c>match_aligned</c> (the matcher the
/// stage uses) is the prototype's own. Boxes are (x0, y0, x1, y1); the arithmetic is float64, as in the prototype.
/// </summary>
public static partial class SlaNetMatch
{
    /// <summary><c>_distance</c>: PaddleX's L1 distance between two boxes.</summary>
    public static double Distance(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double d = System.Math.Abs(b[0] - a[0]) + System.Math.Abs(b[1] - a[1]) + System.Math.Abs(b[2] - a[2]) + System.Math.Abs(b[3] - a[3]);
        return d + System.Math.Min(System.Math.Abs(b[0] - a[0]) + System.Math.Abs(b[1] - a[1]), System.Math.Abs(b[2] - a[2]) + System.Math.Abs(b[3] - a[3]));
    }

    /// <summary><c>_iou</c>.</summary>
    public static double Iou(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        double sa = (a[2] - a[0]) * (a[3] - a[1]), sb = (b[2] - b[0]) * (b[3] - b[1]);
        double l = System.Math.Max(a[0], b[0]), r = System.Math.Min(a[2], b[2]), t = System.Math.Max(a[1], b[1]), btm = System.Math.Min(a[3], b[3]);
        if (l >= r || t >= btm) return 0.0;
        double i = (r - l) * (btm - t);
        return i / (sa + sb - i);
    }

    /// <summary>The first of <paramref name="cells"/> with the smallest (1 − IoU, distance) to <paramref name="box"/>
    /// (<c>d.index(sorted(d, key=lambda t: (t[1], t[0]))[0])</c>).</summary>
    private static int Best(double[][] cells, IReadOnlyList<int>? among, ReadOnlySpan<double> box)
    {
        int n = among?.Count ?? cells.Length, best = -1;
        double bi = 0, bd = 0;
        for (int k = 0; k < n; k++)
        {
            double[] c = cells[among?[k] ?? k];
            double di = 1.0 - Iou(c, box), dd = Distance(c, box);
            if (best < 0 || di < bi || (di == bi && dd < bd))
            {
                best = k;
                bi = di;
                bd = dd;
            }
        }

        return best;
    }

    /// <summary><c>match</c> (PaddleX <c>match_table_and_ocr</c>): cell index → OCR indices, each OCR box to the cell
    /// with the highest IoU, ties broken by the L1 distance.</summary>
    public static Dictionary<int, List<int>> Match(IReadOnlyList<double[]> cells, IReadOnlyList<double[]> ocr)
    {
        double[][] cb = [.. cells];
        var m = new Dictionary<int, List<int>>();
        for (int i = 0; i < ocr.Count; i++)
        {
            int j = Best(cb, null, ocr[i]);
            (m.TryGetValue(j, out var l) ? l : m[j] = []).Add(i);
        }

        return m;
    }

    /// <summary><c>cells_grid</c>: per cell in token order (row, rowspan, colspan), and the row count.</summary>
    public static (List<int[]> Cells, int Rows) CellsGrid(IReadOnlyList<string> tokens)
    {
        var cells = new List<int[]>();
        int r = -1;
        int[]? cur = null;
        foreach (string t in tokens)
        {
            if (t == "<tr>") r++;
            else if (t is "<td" or "<td></td>")
            {
                cur = [r, 1, 1];
                cells.Add(cur);
            }
            else if (cur is not null && t.Contains("rowspan", StringComparison.Ordinal)) cur[1] = FirstInt(t);
            else if (cur is not null && t.Contains("colspan", StringComparison.Ordinal)) cur[2] = FirstInt(t);
        }

        return (cells, r + 1);
    }

    private static int FirstInt(string t) => int.Parse(Digits().Match(t).Value, System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>
    /// <c>match_aligned</c>: drift-tolerant matching. SLANet's rows come from its tokens; only its boxes' order is trusted
    /// vertically. OCR boxes are grouped into text lines (y overlap); a monotone alignment of lines to rows (dynamic
    /// programming: |line centre − row centre| in line heights, <paramref name="skipPen"/> per row left without a line)
    /// puts each line in a row; within the row each box, moved onto the row's centre, goes to the covering cell with
    /// the highest IoU (then the smallest distance).
    /// </summary>
    public static Dictionary<int, List<int>> MatchAligned(IReadOnlyList<string> tokens, IReadOnlyList<double[]> cellsBox,
        IReadOnlyList<double[]> ocrBoxes, double skipPen = 2.0)
    {
        var (grid, R) = CellsGrid(tokens);
        int n = ocrBoxes.Count;
        if (n == 0 || R == 0 || grid.Count != cellsBox.Count) return Match(cellsBox, ocrBoxes);
        double[][] cb = [.. cellsBox], ob = [.. ocrBoxes];
        double lh = System.Math.Max(FastNp.Median(ob.Select(b => b[3] - b[1]).ToArray()), 1.0);
        var ry = new double[R];
        for (int r = 0; r < R; r++)
        {
            var ys = new List<double>();
            for (int k = 0; k < grid.Count; k++)
                if (grid[k][0] == r && grid[k][1] == 1) ys.Add((cb[k][1] + cb[k][3]) / 2);
            if (ys.Count == 0)
                for (int k = 0; k < grid.Count; k++)
                {
                    int[] g = grid[k];
                    if (g[0] <= r && r < g[0] + g[1]) ys.Add(cb[k][1] + (cb[k][3] - cb[k][1]) * (r - g[0] + 0.5) / g[1]);
                }

            ry[r] = ys.Count > 0 ? FastNp.Median(ys.ToArray()) : double.NaN;
        }

        if (ry.All(double.IsNaN)) return Match(cellsBox, ocrBoxes);
        Interp(ry);

        // text lines
        int[] order = [.. Enumerable.Range(0, n).OrderBy(i => ob[i][1])];
        var lines = new List<List<int>>();
        var cur = new List<int>();
        double y0 = 0, y1 = 0;
        foreach (int i in order)
        {
            double a = ob[i][1], b = ob[i][3];
            if (cur.Count > 0 && System.Math.Min(y1, b) - System.Math.Max(y0, a) > 0.5 * System.Math.Min(y1 - y0, b - a))
            {
                cur.Add(i);
                (y0, y1) = (System.Math.Min(y0, a), System.Math.Max(y1, b));
            }
            else
            {
                if (cur.Count > 0) lines.Add(cur);
                (cur, y0, y1) = ([i], a, b);
            }
        }

        lines.Add(cur);
        double[] ly = [.. lines.Select(L => FastNp.Median(L.Select(i => (ob[i][1] + ob[i][3]) / 2).ToArray()))];
        int Ln = lines.Count;
        var D = new double[Ln, R];
        var B = new int[Ln, R];
        for (int r = 0; r < R; r++) D[0, r] = System.Math.Abs(ly[0] - ry[r]) / lh + skipPen * r;
        for (int i = 1; i < Ln; i++)
        {
            for (int r = 0; r < R; r++)
            {
                double best = D[i - 1, r];
                int arg = r;   // same row (a cell with several lines)
                for (int q = 0; q < r; q++)
                {
                    double v = D[i - 1, q] + skipPen * (r - q - 1);
                    if (v < best) (best, arg) = (v, q);
                }

                D[i, r] = System.Math.Abs(ly[i] - ry[r]) / lh + best;
                B[i, r] = arg;
            }
        }

        int rr = 0;
        double bestEnd = double.PositiveInfinity;
        for (int r = 0; r < R; r++)
        {
            double v = D[Ln - 1, r] + skipPen * (R - 1 - r);
            if (v < bestEnd || (r == 0)) (bestEnd, rr) = (v, r);
        }

        var rows = new int[Ln];
        for (int i = Ln - 1; i >= 0; i--)
        {
            rows[i] = rr;
            rr = B[i, rr];
        }

        var m = new Dictionary<int, List<int>>();
        Span<double> box = stackalloc double[4];
        for (int li = 0; li < Ln; li++)
        {
            int r = rows[li];
            List<int> cand = [.. Enumerable.Range(0, grid.Count).Where(k => grid[k][0] <= r && r < grid[k][0] + grid[k][1])];
            if (cand.Count == 0) continue;
            double dy = ry[r] - ly[li];   // the line moved onto its row's centre: SLANet's vertical drift removed
            foreach (int i in lines[li])
            {
                box[0] = ob[i][0];
                box[1] = ob[i][1] + dy;
                box[2] = ob[i][2];
                box[3] = ob[i][3] + dy;
                int c = cand[Best(cb, cand, box)];
                (m.TryGetValue(c, out var l) ? l : m[c] = []).Add(i);
            }
        }

        return m;
    }

    /// <summary><c>np.interp(idx, idx[ok], ry[ok])</c> in place: the NaN entries of <paramref name="y"/> (indexed
    /// 0..n−1) interpolated linearly between the known ones, held constant past the ends.</summary>
    private static void Interp(double[] y)
    {
        int[] xp = [.. Enumerable.Range(0, y.Length).Where(i => !double.IsNaN(y[i]))];
        double[] fp = [.. xp.Select(i => y[i])];
        for (int x = 0; x < y.Length; x++)
        {
            if (!double.IsNaN(y[x])) continue;
            if (x < xp[0]) y[x] = fp[0];
            else if (x > xp[^1]) y[x] = fp[^1];
            else
            {
                int j = 0;
                while (xp[j + 1] < x) j++;
                double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
                y[x] = slope * (x - xp[j]) + fp[j];
            }
        }
    }

    /// <summary><c>reading_order</c>: <paramref name="ids"/> (one per box) in reading order — lines by vertical overlap
    /// (more than half the lower height), each left to right.</summary>
    public static List<int> ReadingOrder(IReadOnlyList<float[]> boxes, IReadOnlyList<int> ids)
    {
        int[] order = [.. Enumerable.Range(0, ids.Count).OrderBy(k => (double)boxes[k][1])];
        var lines = new List<List<int>>();
        double y0 = 0, y1 = 0;
        foreach (int k in order)
        {
            double a = boxes[k][1], b = boxes[k][3];
            if (lines.Count > 0 && System.Math.Min(y1, b) - System.Math.Max(y0, a) > 0.5 * System.Math.Min(y1 - y0, b - a))
            {
                lines[^1].Add(k);
                (y0, y1) = (System.Math.Min(y0, a), System.Math.Max(y1, b));
            }
            else
            {
                lines.Add([k]);
                (y0, y1) = (a, b);
            }
        }

        return [.. lines.SelectMany(L => L.OrderBy(k => (double)boxes[k][0])).Select(k => ids[k])];
    }

    /// <summary><c>html</c> (PaddleX <c>get_html_result</c>, without its <c>&lt;b&gt;</c> handling): the structure tokens
    /// with each cell's matched texts (stripped, empty ones dropped) joined by spaces and HTML-escaped.</summary>
    public static string Html(IReadOnlyList<string> tokens, IReadOnlyDictionary<int, List<int>> m, IReadOnlyList<string> texts)
    {
        var sb = new StringBuilder("<table>");
        int k = 0;
        foreach (string tag in tokens)
        {
            if (tag.Contains("</td>", StringComparison.Ordinal))
            {
                if (tag == "<td></td>") sb.Append("<td>");
                if (m.TryGetValue(k, out var ids))
                    sb.Append(Escape(string.Join(" ", ids.Select(i => PyUnicode.Strip(texts[i])).Where(p => p.Length > 0))));
                sb.Append("</td>");
                k++;
            }
            else sb.Append(tag);
        }

        return sb.Append("</table>").ToString();
    }

    /// <summary>Python's <c>html.escape(s)</c> (quote=True).</summary>
    public static string Escape(string s) =>
        s.Replace("&", "&amp;", StringComparison.Ordinal).Replace("<", "&lt;", StringComparison.Ordinal)
            .Replace(">", "&gt;", StringComparison.Ordinal).Replace("\"", "&quot;", StringComparison.Ordinal)
            .Replace("'", "&#x27;", StringComparison.Ordinal);

    /// <summary><c>drop_empty_rows</c>: rows whose cells are all empty (a rule or a gap SLANet read as a row), unless a
    /// cell of the table spans rows.</summary>
    public static string DropEmptyRows(string h) => h.Contains("rowspan", StringComparison.Ordinal) ? h : EmptyRow().Replace(h, "");

    [GeneratedRegex("<tr>(?:<td(?: colspan=\"\\d+\")?></td>)+</tr>", RegexOptions.CultureInvariant)]
    private static partial Regex EmptyRow();

    [GeneratedRegex("\\d+", RegexOptions.CultureInvariant)]
    private static partial Regex Digits();
}
