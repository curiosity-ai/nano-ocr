namespace NanoOcr.Markdown;

// Ported from PicoOCR (pico/ in this repository, Apache-2.0): pico/src/PicoOcr/Pipeline/PageElements.cs, which feeds its
// PaddleOCR-style markdown. Here the elements are built from NanoOCR's blocks (PageMarkdown.Elements).

/// <summary>What a <see cref="PageElement"/> is rendered as.</summary>
public enum ElementKind
{
    /// <summary>A paragraph (text, footnote, form, figure text, code, page furniture).</summary>
    Paragraph,

    /// <summary>A <c>heading</c> block (PaddleOCR's <c>paragraph_title</c>, or <c>doc_title</c>).</summary>
    Heading,

    /// <summary>A <c>list</c> block: its items (NanoOCR writes one block per item).</summary>
    List,

    /// <summary>A <c>table</c> block with its cell grid.</summary>
    Table,

    /// <summary>A <c>caption</c> block (PaddleOCR's <c>table_title</c> / <c>figure_title</c>).</summary>
    Caption,

    /// <summary>An <c>equation</c> block: display math (PaddleOCR's <c>display_formula</c>).</summary>
    Equation,
}

/// <summary>One cell of a <see cref="TableGrid"/>; an empty cell has empty text.</summary>
/// <param name="Text">The cell's text, unescaped.</param>
/// <param name="ColSpan">Columns the cell covers.</param>
/// <param name="RowSpan">Rows the cell covers.</param>
public sealed record GridCell(string Text, int ColSpan = 1, int RowSpan = 1);

/// <summary>One row of a <see cref="TableGrid"/>.</summary>
/// <param name="Cells">The row's cells, left to right (a cell covered by a row span from above is not repeated).</param>
/// <param name="Header">Whether the row is a header row (<c>&lt;th&gt;</c> in NanoOCR's HTML).</param>
public sealed record GridRow(IReadOnlyList<GridCell> Cells, bool Header);

/// <summary>A table's cells, rows top to bottom, each covering <see cref="Columns"/> columns.</summary>
public sealed class TableGrid
{
    /// <summary>Creates a grid.</summary>
    public TableGrid(int columns, List<GridRow> rows)
    {
        Columns = columns;
        Rows = rows;
        OwnRows = rows.Count;
    }

    /// <summary>The rows the table was assembled with, before any merge.</summary>
    public int OwnRows { get; }

    /// <summary>Drops rows a merge appended.</summary>
    public void Unmerge() => Rows.RemoveRange(OwnRows, Rows.Count - OwnRows);

    /// <summary>The number of columns.</summary>
    public int Columns { get; }

    /// <summary>The rows; a table merged across a page break gains the next page's rows.</summary>
    public List<GridRow> Rows { get; }
}

/// <summary>
/// One block of a page in the form the markdown writer consumes: the text NanoOCR's HTML shows for the block (the same
/// joins, hyphenation and clean-up, see <see cref="PageMarkdown"/>), so the markdown and the HTML say the same words,
/// and the document-level passes (<see cref="MarkdownDocument"/>) can rework them across pages.
/// </summary>
public sealed class PageElement
{
    /// <summary>NanoOCR's block label (text, heading, page_furniture, list, caption, footnote, equation, code, table, form,
    /// figure).</summary>
    public string Label { get; init; } = "";

    /// <summary>How the block renders.</summary>
    public ElementKind Kind { get; init; }

    /// <summary>A <c>page_furniture</c> block (header, footer, page number): left out unless furniture is kept.</summary>
    public bool Furniture { get; init; }

    /// <summary>The rendered text of a paragraph, heading, caption or equation.</summary>
    public string Text { get; init; } = "";

    /// <summary>A list's items.</summary>
    public IReadOnlyList<string> Items { get; init; } = [];

    /// <summary>Title rows lifted out of the table, in order (NanoOCR lifts none; kept for the merger's test).</summary>
    public IReadOnlyList<string> TableTitles { get; init; } = [];

    /// <summary>The table's cells, for <see cref="ElementKind.Table"/>.</summary>
    public TableGrid? Table { get; init; }

    /// <summary>The block's box (<c>x0, y0, x1, y1</c>, page pixels).</summary>
    public float[] Box { get; init; } = [0, 0, 0, 0];

    /// <summary>The size of the block's text in pixels (the median of its lines' sizes).</summary>
    public float LineHeight { get; init; }

    /// <summary>Set by <see cref="MarkdownDocument"/> on the heading it takes for the document's title (<c># </c>).</summary>
    public bool DocTitle { get; set; }

    /// <summary>The heading's depth, 1 being a top-level section, when <see cref="MarkdownOptions.TitleLevels"/> assigned
    /// one (written with <c>level + 1</c> hashes, as PaddleOCR does).</summary>
    public int? TitleLevel { get; set; }

    /// <summary>Set on a table whose rows <see cref="TableMerger"/> moved into the same table on the previous page; it then
    /// renders as nothing.</summary>
    public bool MergedIntoPrevious { get; set; }
}
