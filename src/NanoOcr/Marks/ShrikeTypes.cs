namespace NanoOcr;

// The data shrike passes between its modules (Python: plain dicts), in PDF points with y going DOWN. These are the
// interface between Marks/ and shrike/extract.py's port (Text/): ShrikeExtract.ExtractPage builds a ShrikePage.

/// <summary>
/// A word (Python: <c>dict(text, x0, y0, x1, y1, size, color, chars, line, link)</c> from <c>extract._words</c>, plus
/// <c>invisible</c> from <c>_finish_page</c>, <c>glue_left</c> / <c>glue_right</c> from <c>split_at_rule_ends</c>, and
/// <c>img</c> on words read from a page image). y0 / y1 are the font's loose box.
/// </summary>
public sealed class ShrikeWord
{
    public required string Text { get; set; }
    public double X0 { get; set; }
    public double Y0 { get; set; }
    public double X1 { get; set; }
    public double Y1 { get; set; }
    /// <summary>Loose box height (font ascent + descent), points.</summary>
    public double Size { get; set; }
    /// <summary>Fill colour (r, g, b), 0..255.</summary>
    public (int R, int G, int B) Color { get; set; }
    /// <summary>Per character, its tight box's left and right (points).</summary>
    public List<(double X0, double X1)> Chars { get; set; } = [];
    /// <summary>Line id: words of one text line share it.</summary>
    public int Line { get; set; }
    public bool Link { get; set; }
    public bool Invisible { get; set; }
    public bool GlueLeft { get; set; }
    public bool GlueRight { get; set; }
    /// <summary><c>w.get("img", 0)</c>: 1 for a word read from a page image (OCR).</summary>
    public int Img { get; set; }

    /// <summary><c>dict(w)</c>: a shallow copy (the chars list is shared, as in Python).</summary>
    public ShrikeWord Clone() => (ShrikeWord)MemberwiseClone();
}

/// <summary>
/// A candidate rule: a thin horizontal stroke or bar that could be an underline or strikeout (Python:
/// <c>dict(x0, y0, x1, y1, thick, color, kind, dash)</c>, <c>extract._walk</c>). A reference type on purpose: features.py
/// tells rules apart by identity (<c>q is not r</c>).
/// </summary>
public sealed class ShrikeRule
{
    public double X0 { get; set; }
    public double Y0 { get; set; }
    public double X1 { get; set; }
    public double Y1 { get; set; }
    public double Thick { get; set; }
    public (int R, int G, int B) Color { get; set; }
    /// <summary>"path" (stroked), "rect" (filled) or "image" (found in pixels).</summary>
    public string Kind { get; set; } = "path";
    /// <summary>1 for a dashed stroke.</summary>
    public int Dash { get; set; }

    public ShrikeRule Clone() => (ShrikeRule)MemberwiseClone();
}

/// <summary>
/// Python <c>extract.extract_page</c>'s result: <c>dict(words, rules, wh, images, n_visible_chars)</c>; boxes in page
/// points, y down.
/// </summary>
public sealed class ShrikePage
{
    public required List<ShrikeWord> Words { get; init; }
    public required List<ShrikeRule> Rules { get; init; }
    public required double Width { get; init; }
    public required double Height { get; init; }
    /// <summary>Boxes (x0, y0, x1, y1) of the page's image objects.</summary>
    public List<(double X0, double Y0, double X1, double Y1)> Images { get; init; } = [];
    public int NVisibleChars { get; init; }
}

/// <summary>One marked word of a span: its text and its box (rounded to 0.01 pt).</summary>
public sealed record ShrikeSpanWord(string Text, double[] Bbox);

/// <summary>
/// A detected span (Python: the dict <c>detect._page_spans</c> builds): page (0-based), kind ("strike" or "underline"),
/// text, bbox [x0, y0, x1, y1] in PDF points from the top-left corner, source ("text" or "image"), left / right context
/// words, glue_left / glue_right, and its words.
/// </summary>
public sealed record ShrikeSpan
{
    public required int Page { get; init; }
    public required string Kind { get; init; }
    public required string Text { get; init; }
    public required double[] Bbox { get; init; }
    public required string Source { get; init; }
    public string Left { get; init; } = "";
    public string Right { get; init; } = "";
    public bool GlueLeft { get; init; }
    public bool GlueRight { get; init; }
    public List<ShrikeSpanWord> Words { get; init; } = [];
}
