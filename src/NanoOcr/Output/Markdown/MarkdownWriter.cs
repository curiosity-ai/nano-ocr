using System.Text;
using System.Text.RegularExpressions;

namespace NanoOcr.Markdown;

// Ported from PicoOCR (pico/ in this repository, Apache-2.0): pico/src/PicoOcr/Pipeline/MarkdownWriter.cs, itself following
// PaddleX's MarkdownConverter and build_handle_funcs_dict as the sibling port PaddleOcrSharp (curiosity-ai/PaddleOCR,
// dotnet/) reproduces them. PicoOCR's Reference style (Indra's page_markdown) has no NanoOCR counterpart and is not ported.

/// <summary>Markdown settings (<see cref="MarkdownWriter"/>, <see cref="MarkdownDocument"/>).</summary>
public sealed record MarkdownOptions
{
    /// <summary>The PaddleOCR-style markdown, decorated, with the document title and no other document-level pass.</summary>
    public static MarkdownOptions Default { get; } = new();

    /// <summary>
    /// PaddleOCR's <c>pretty</c> rendering (the default there too): tables carry border and centring styles and captions
    /// are centred in a <c>div</c>. Off gives its plain variant: unstyled table HTML, captions as text.
    /// </summary>
    public bool Pretty { get; init; } = true;

    /// <summary>
    /// Set every heading's depth from the whole document (numbering, numbering style's first appearance, text size), as
    /// PaddleOCR's <c>AssignTitleLevels</c> does (<see cref="Markdown.TitleLevels"/>). Off, a heading's depth comes from its
    /// numbering alone (<c>1.2 …</c> is deeper than <c>1 …</c>).
    /// </summary>
    public bool TitleLevels { get; init; }

    /// <summary>
    /// Rejoin a table that a page break split in two, as PaddleOCR's <c>MergeTablesAcrossPages</c> does
    /// (<see cref="TableMerger"/>). Needs the whole document: <see cref="NanoOCR"/> then holds a file's pages until its
    /// last one is done.
    /// </summary>
    public bool MergeTables { get; init; }

    /// <summary>
    /// Take a document's first heading for its title (written <c># </c>, as PaddleOCR writes a <c>doc_title</c>) when it
    /// opens the first page and its text is clearly the largest of the document's headings.
    /// </summary>
    public bool DocTitle { get; init; } = true;

    /// <summary>Whether rendering a page needs the document's other pages (without it, the title test runs page by page,
    /// on each page with the first one alone able to open the document).</summary>
    public bool NeedsDocument => TitleLevels || MergeTables;
}

/// <summary>
/// Renders <see cref="PageElement"/>s as the markdown PaddleOCR's document parser writes (PaddleX's
/// <c>MarkdownConverter</c>), so the output of NanoOCR, PicoOCR and PaddleOCR-VL can be consumed the same way.
/// </summary>
/// <remarks>
/// NanoOCR's labels map onto PaddleOCR's: <c>heading</c> → <c>paragraph_title</c> (or <c>doc_title</c>), <c>caption</c> →
/// <c>table_title</c>, <c>table</c> → <c>table</c>, <c>equation</c> → <c>display_formula</c>, <c>page_furniture</c> →
/// <c>header</c> / <c>footer</c> (dropped unless kept), everything else → <c>text</c>. Blocks are separated by a blank
/// line; a heading's hashes come from its numbering (<c>format_title</c>), from <see cref="PageElement.TitleLevel"/> or,
/// for the document title, <c>#</c>; a table is one line of HTML, every cell a <c>&lt;td&gt;</c>, after an empty line,
/// styled when pretty; a caption is centred in a <c>div</c> when pretty. Math stays as NanoOCR writes it (<c>$…$</c> inline,
/// <c>$$…$$</c> display).
/// </remarks>
public static partial class MarkdownWriter
{
    // markdown_format_funcs.format_title's numbering pattern, as PaddleOcrSharp.MarkdownWriter has it.
    [GeneratedRegex(
        @"^\s*((?:[1-9][0-9]*(?:\.[1-9][0-9]*)*[\.、]?|[\(\（](?:[1-9][0-9]*|[一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+)[\)\）]|[一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+[、\.]?|(?:I|II|III|IV|V|VI|VII|VIII|IX|X)(?:\.|\s)))(\s*)(.*)$")]
    private static partial Regex TitleNumbering();

    private const string PrettyTable = "<table border=1 style='margin: auto; word-wrap: break-word;'>";
    private const string PrettyCell = "<td style='text-align: center; word-wrap: break-word;'>";

    /// <summary>Renders one page's elements.</summary>
    /// <param name="elements">The page's elements, in reading order.</param>
    /// <param name="options">Markdown settings.</param>
    /// <param name="keepFurniture">Keep page headers and footers.</param>
    public static string Write(IReadOnlyList<PageElement> elements, MarkdownOptions options, bool keepFurniture = false)
    {
        var parts = new List<string>();
        foreach (PageElement e in elements)
        {
            if ((e.Furniture && !keepFurniture) || e.MergedIntoPrevious) continue;
            if (e.Furniture && e.Kind != ElementKind.Table)
            {
                // PaddleOCR's header and footer handlers pass the content through.
                parts.Add(e.Text);
                continue;
            }

            switch (e.Kind)
            {
                case ElementKind.Heading:
                    parts.Add(e.DocTitle ? $"# {e.Text}"
                        : e.TitleLevel is int level ? $"{new string('#', level + 1)} {e.Text}"
                        : FormatTitle(e.Text));
                    break;
                case ElementKind.Table:
                    foreach (string title in e.TableTitles) parts.Add(Caption(title, options));
                    parts.Add(PaddleTable(e.Table!, options.Pretty));
                    break;
                case ElementKind.List:
                    parts.Add(string.Join("\n\n", e.Items));
                    break;
                case ElementKind.Caption:
                    parts.Add(Caption(e.Text, options));
                    break;
                default:
                    parts.Add(e.Text);
                    break;
            }
        }

        return string.Join("\n\n", parts.Where(p => p.Length > 0));
    }

    /// <summary>
    /// A table as PaddleOCR writes it: <c>convert_otsl_to_html</c>'s single-line markup, every cell a <c>&lt;td&gt;</c>,
    /// behind the newline the table handler prepends — styled (<c>pretty</c>) or with the extra newline of its plain variant.
    /// As upstream's string replacement, a spanning cell (<c>&lt;td colspan=…&gt;</c>) keeps no style.
    /// </summary>
    public static string PaddleTable(TableGrid grid, bool pretty)
    {
        var sb = new StringBuilder("<table>");
        foreach (GridRow row in grid.Rows)
        {
            sb.Append("<tr>");
            foreach (GridCell cell in row.Cells)
            {
                sb.Append("<td");
                if (cell.RowSpan > 1) sb.Append($" rowspan=\"{cell.RowSpan}\"");
                if (cell.ColSpan > 1) sb.Append($" colspan=\"{cell.ColSpan}\"");
                sb.Append('>').Append(HtmlEscape(cell.Text)).Append("</td>");
            }

            sb.Append("</tr>");
        }

        string html = sb.Append("</table>").ToString();
        return pretty
            ? "\n" + html.Replace("<table>", PrettyTable, StringComparison.Ordinal).Replace("<td>", PrettyCell, StringComparison.Ordinal)
            : "\n\n" + html;
    }

    /// <summary>A caption (<c>table_title</c>): centred in a <c>div</c> when pretty.</summary>
    private static string Caption(string text, MarkdownOptions options) =>
        options.Pretty ? $"<div style=\"text-align: center;\">{text}</div>\n" : text;

    /// <summary><c>format_title</c>: a heading whose depth follows its numbering — <c>## </c> plus one <c>#</c> per dot.</summary>
    public static string FormatTitle(string content)
    {
        string title = content;
        Match match = TitleNumbering().Match(title);
        if (match.Success) title = match.Groups[1].Value.Trim() + " " + match.Groups[3].Value.TrimStart();
        title = title.TrimEnd('.');
        int level = title.Contains('.', StringComparison.Ordinal) ? title.Count(c => c == '.') + 1 : 1;
        return $"{new string('#', level + 1)} {title}";
    }

    /// <summary>Python's <c>html.escape(s, quote=False)</c>: the cells' escaping in PicoOCR's markdown.</summary>
    public static string HtmlEscape(string s) =>
        s.AsSpan().IndexOfAny("&<>") < 0 ? s : s.Replace("&", "&amp;", StringComparison.Ordinal).Replace("<", "&lt;", StringComparison.Ordinal).Replace(">", "&gt;", StringComparison.Ordinal);
}
