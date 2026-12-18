namespace MynaOcr;

/// <summary>
/// Port of <c>pdfpage.Chars</c>: a page's text-layer characters in the rendered page's pixel frame (see
/// <see cref="PdfPage"/>). Boxes are <c>float[4]</c> rows (x0, y0, x1, y1), float32 like the numpy arrays; the arrays and
/// lists are shared the way Python shares them (<see cref="PdfPage.Turn"/> keeps <see cref="Text"/>,
/// <see cref="Invisible"/>, <see cref="Size"/>... of the page it turns, as <c>turn</c> does).
/// </summary>
public sealed class Chars
{
    /// <summary>One string per character (one code point, except where a later stage rewrites it).</summary>
    public required List<string> Text { get; init; }
    /// <summary>[N][4] font box, pixels.</summary>
    public required float[][] Loose { get; init; }
    /// <summary>[N][4] glyph (ink) box, pixels.</summary>
    public required float[][] Tight { get; init; }
    /// <summary>[N] font size, pixels.</summary>
    public required float[] Size { get; init; }
    /// <summary>[N] direction in quarter turns on the rendered page; -1 when not a quarter turn.</summary>
    public required sbyte[] Quarter { get; init; }
    public required bool[] Generated { get; init; }
    /// <summary>[N] font weight (-1 unknown).</summary>
    public required short[] Weight { get; init; }
    public required bool[] Invisible { get; init; }
    /// <summary>Characters pdfium could not map to Unicode.</summary>
    public int Unmapped { get; set; }
    /// <summary>... of them in a TeX math font.</summary>
    public int UnmappedMath { get; set; }
    /// <summary>[N] font base names without a subset prefix ("" unknown). Python: an empty list means "no fonts".</summary>
    public List<string> Font { get; init; } = [];
    /// <summary>[N] font descriptor flags.</summary>
    public int[] Flags { get; init; } = [];
    /// <summary>[N][2] baseline origin, pixels (NaN where pdfium has none).</summary>
    public float[][] Origin { get; init; } = [];
    /// <summary>[N] fill colour 0xRRGGBB (-1 unknown).</summary>
    public int[] Fill { get; init; } = [];

    /// <summary>Python's <c>ch.absorbed</c> (set by <c>pipeline._layer_glyph_fixes</c>; null when never set).</summary>
    public HashSet<int>? Absorbed { get; set; }

    /// <summary>Python's <c>ch.ink_sp</c> (set by the pipeline from <c>_ink_artefact_spaces</c>; null when never set).</summary>
    public HashSet<int>? InkSp { get; set; }

    /// <summary>
    /// Python's <c>ch.shrike_raw</c>: pdfium's raw per-character answers and the page's links and strokes for the marks
    /// pass (see <see cref="ShrikeExtract.ExtractPage(ShrikeRaw)"/>).
    /// </summary>
    public ShrikeRaw? ShrikeRaw { get; set; }

    /// <summary><c>len(chars)</c>.</summary>
    public int Count => Text.Count;
}
