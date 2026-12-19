using System.Net;
using System.Text.RegularExpressions;

namespace NanoOcr.Markdown;

/// <summary>
/// NanoOCR's blocks as <see cref="PageElement"/>s for the PaddleOCR-style markdown (as PicoOCR maps Indra's classes onto
/// PaddleOCR's labels). Each element's text is what <c>render.page_html</c> shows for the block — the same line joins,
/// hyphenation, cross-block word repair and clean-up — so the markdown and the HTML say the same words in the same order;
/// only the markup differs (and the strike / underline marks, which only the HTML carries).
/// </summary>
public static partial class PageMarkdown
{
    [GeneratedRegex(@"<tr>(.*?)</tr>", RegexOptions.CultureInvariant)]
    private static partial Regex RowRe();

    [GeneratedRegex(@"<(t[hd])((?: (?:rowspan|colspan)=""\d+"")*)>(.*?)</\1>", RegexOptions.CultureInvariant)]
    private static partial Regex CellRe();

    [GeneratedRegex(@"(rowspan|colspan)=""(\d+)""", RegexOptions.CultureInvariant)]
    private static partial Regex SpanRe();

    /// <summary>The page's blocks, in reading order, as markdown elements.</summary>
    public static List<PageElement> Elements(Page page)
    {
        var elements = new List<PageElement>(page.Blocks.Count);
        Dictionary<int, string> over = Render.CrossBlock(page);
        for (int k = 0; k < page.Blocks.Count; k++)
        {
            Block bl = page.Blocks[k];
            float size = LineSize(page, bl);
            float[] box = Box.Copy(bl.Box);
            if (bl.Label == "list")
            {
                string item = Render.CleanText(Render.BlockText(page, bl.Segs));
                elements.Add(new PageElement { Label = bl.Label, Kind = ElementKind.List, Items = item.Length > 0 ? [item] : [], Box = box, LineHeight = size });
                continue;
            }

            if (bl.Label == "table" && !string.IsNullOrEmpty(bl.Html))
            {
                elements.Add(new PageElement { Label = bl.Label, Kind = ElementKind.Table, Table = ParseTable(bl.Html), Box = box, LineHeight = size });
                continue;
            }

            string t = over.TryGetValue(k, out string? o) ? o : Render.BlockText(page, bl.Segs);
            if (t.Length == 0) continue;
            t = Render.CleanText(t);
            ElementKind kind = bl.Label switch
            {
                "heading" => ElementKind.Heading,
                "caption" => ElementKind.Caption,
                "equation" => ElementKind.Equation,
                _ => ElementKind.Paragraph,
            };
            elements.Add(new PageElement
            {
                Label = bl.Label, Kind = kind, Furniture = bl.Label == "page_furniture", Text = t, Box = box, LineHeight = size,
            });
        }

        return elements;
    }

    /// <summary>The page's markdown on its own (the title test as for a first page; no merging, no title levels).</summary>
    public static string Write(Page page, MarkdownOptions? options = null, bool keepFurniture = false) =>
        MarkdownDocument.Finish([Elements(page)], options ?? MarkdownOptions.Default, keepFurniture)[0];

    /// <summary>
    /// A table block's HTML (as <c>tables.py</c> writes it: one <c>&lt;tr&gt;</c> a line, header rows in
    /// <c>&lt;th&gt;</c>, spans as attributes, a cell's lines joined by <c>&lt;br&gt;</c>) as a grid; a cell's lines are
    /// joined by a space.
    /// </summary>
    public static TableGrid ParseTable(string html)
    {
        var rows = new List<GridRow>();
        var covered = new List<int>();   // per column: rows still covered by a row span from above
        int columns = 0;
        foreach (Match r in RowRe().Matches(html))
        {
            var cells = new List<GridCell>();
            bool header = true;
            int col = 0;
            var next = new List<int>(covered);
            foreach (Match c in CellRe().Matches(r.Groups[1].Value))
            {
                header &= c.Groups[1].Value == "th";
                int rs = 1, cs = 1;
                foreach (Match a in SpanRe().Matches(c.Groups[2].Value))
                {
                    if (a.Groups[1].Value == "rowspan") rs = int.Parse(a.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture);
                    else cs = int.Parse(a.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture);
                }

                while (col < covered.Count && covered[col] > 0) col++;
                string text = string.Join(" ", c.Groups[3].Value.Split("<br>").Select(l => Render.CleanText(WebUtility.HtmlDecode(l))).Where(l => l.Length > 0));
                cells.Add(new GridCell(text, cs, rs));
                for (int j = col; j < col + cs; j++)
                {
                    while (next.Count <= j) next.Add(0);
                    next[j] = System.Math.Max(next[j], rs);
                }

                col += cs;
            }

            int width = System.Math.Max(col, covered.Count(x => x > 0) + cells.Sum(x => x.ColSpan));
            columns = System.Math.Max(columns, width);
            rows.Add(new GridRow(cells, header && cells.Count > 0));
            covered = [.. next.Select(x => System.Math.Max(0, x - 1))];
        }

        return new TableGrid(columns, rows);
    }

    /// <summary>The block's text size: the middle of its lines' sizes (as <c>render._heading_levels</c> takes it), else
    /// the middle of their box heights.</summary>
    private static float LineSize(Page page, Block bl)
    {
        var sz = new List<double>();
        foreach (int i in bl.Segs)
            if (page.Segs[i].Size is double s and not 0 && !double.IsNaN(s)) sz.Add(s);
        if (sz.Count == 0)
            foreach (int i in bl.Segs)
                sz.Add(page.Segs[i].Box[3] - page.Segs[i].Box[1]);
        if (sz.Count == 0) return 0;
        sz.Sort();
        return (float)sz[sz.Count / 2];
    }
}
