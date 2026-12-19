namespace NanoOcr.Markdown;

// Ported from PicoOCR (pico/ in this repository, Apache-2.0): pico/src/PicoOcr/Pipeline/MarkdownDocument.cs.

/// <summary>
/// The document-level markdown passes — the document title, heading levels (<see cref="TitleLevels"/>) and tables split
/// by page breaks (<see cref="TableMerger"/>) — and the rendering of each page's markdown after them.
/// <see cref="NanoOCR"/> runs this over each file's pages.
/// </summary>
public static class MarkdownDocument
{
    /// <summary>A heading is the document's title when its text is at least this much taller than every other heading's.</summary>
    public const float TitleSize = 1.25f;

    /// <summary>
    /// Applies the document-level passes <paramref name="options"/> asks for to a document's pages and renders their
    /// markdown. Calling it again (with other options, say) starts from the pages as recognized.
    /// </summary>
    /// <param name="pages">Each page's elements, in order (or a run of them, see <paramref name="first"/>).</param>
    /// <param name="options">Markdown settings.</param>
    /// <param name="keepFurniture">Keep page headers and footers.</param>
    /// <param name="first">Whether <paramref name="pages"/> starts with the document's first page, the one a title can open.</param>
    /// <returns>Each page's markdown.</returns>
    public static string[] Finish(IReadOnlyList<IReadOnlyList<PageElement>> pages, MarkdownOptions options, bool keepFurniture = false, bool first = true)
    {
        foreach (PageElement e in pages.SelectMany(x => x))
        {
            e.DocTitle = false;
            e.TitleLevel = null;
            e.MergedIntoPrevious = false;
            e.Table?.Unmerge();
        }

        if (options.DocTitle && first && pages.Count > 0) MarkTitle(pages);
        if (options.MergeTables) TableMerger.Apply(pages);
        if (options.TitleLevels) TitleLevels.Apply(pages);
        return [.. pages.Select(p => MarkdownWriter.Write(p, options, keepFurniture))];
    }

    /// <summary>
    /// The title test: the first element of the first page (furniture aside) is a heading, there is another heading among
    /// <paramref name="pages"/>, and its text is <see cref="TitleSize"/> taller than each of theirs.
    /// </summary>
    private static void MarkTitle(IReadOnlyList<IReadOnlyList<PageElement>> pages)
    {
        PageElement? opening = pages[0].FirstOrDefault(e => !e.Furniture);
        if (opening is not { Kind: ElementKind.Heading }) return;
        var others = pages.SelectMany(p => p).Where(e => e.Kind == ElementKind.Heading && !e.Furniture && e != opening).ToList();
        if (others.Count > 0 && others.All(e => opening.LineHeight >= TitleSize * e.LineHeight)) opening.DocTitle = true;
    }
}
