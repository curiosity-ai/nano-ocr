namespace NanoOcr;

// Port of document.py: a page's result (segments, blocks in reading order, HTML).
//
// Boxes are float[4] (x0, y0, x1, y1) in page pixels, float32 like the numpy arrays they port, and they alias the way
// numpy arrays do: Python's `b = seg.box; b[0] = ...` mutates the segment, `seg.box.copy()` is `(float[])box.Clone()`
// (or Box.Copy). Keep the aliasing the Python code relies on, and copy where it copies.

/// <summary>One word of a segment: its box in page pixels and its text (Python: the tuple <c>(box, text)</c>).</summary>
public sealed record class Word(float[] Box, string Text);

/// <summary>A line segment from the text layer or from OCR (Python: <c>document.Seg</c>).</summary>
public sealed class Seg
{
    public required string Text { get; set; }
    /// <summary>[4] page pixels (ink).</summary>
    public required float[] Box { get; set; }
    /// <summary>Font size / line height, pixels (a Python float: double).</summary>
    public required double Size { get; set; }
    public float Bold { get; set; }
    public int Quarter { get; set; }
    /// <summary>[(box [4], text)].</summary>
    public List<Word> Words { get; set; } = [];
    /// <summary>"text" (text layer) or "ocr".</summary>
    public string Source { get; set; } = "text";
    public double Conf { get; set; } = 1.0;
    /// <summary>Text line id: segments of one printed line share it.</summary>
    public int Line { get; set; } = -1;
    /// <summary>Text layer: per word, its character ids (Chars).</summary>
    public List<List<int>> Chars { get; set; } = [];
    /// <summary>Text layer: per word, its loose (font) box [4].</summary>
    public List<float[]> WLoose { get; set; } = [];
    /// <summary>OCR lines with Han / kana: the space-split words (<see cref="Words"/> holds one per character).</summary>
    public List<Word>? WSpaced { get; set; }
    /// <summary>OCR line whose text came (mostly) from the handwriting reader.</summary>
    public bool Hw { get; set; }
    /// <summary>(text, words) of L's own reading when the handwriting reader replaced it.</summary>
    public (string Text, List<Word> Words)? Alt { get; set; }
    /// <summary>L's own confidence for that reading.</summary>
    public double AltConf { get; set; }
    /// <summary>WordGraph's own label for this segment.</summary>
    public string? Wg { get; set; }
    /// <summary>Not in Python: WordGraph's class probabilities summed over the segment's words, normalised to sum 1, in
    /// <c>WordGraph.Classes</c> order (null when the segment was not laid out by WordGraph). Read by the table-quality
    /// signals (<see cref="NanoOcrOptions.TableQuality"/>).</summary>
    public float[]? WgProbs { get; set; }

    /// <summary><c>dataclasses.replace(seg)</c>: a shallow copy (lists and boxes shared, as in Python).</summary>
    public Seg Clone() => (Seg)MemberwiseClone();
}

/// <summary>A layout region (Python: <c>document.Block</c>).</summary>
public sealed class Block
{
    public Block(string label, List<int> segs, float[] box, string? html = null)
    {
        Label = label;
        Segs = segs;
        Box = box;
        Html = html;
    }

    public string Label { get; set; }
    /// <summary>Indices into <see cref="Page.Segs"/>, in reading order.</summary>
    public List<int> Segs { get; set; }
    public float[] Box { get; set; }
    /// <summary>Set for blocks rendered specially (tables).</summary>
    public string? Html { get; set; }
    /// <summary>Not in Python: what the table stages measured about this table block, when
    /// <see cref="NanoOcrOptions.TableQuality"/> is on (null otherwise).</summary>
    public Tables.TableEvidence? TableEvidence { get; set; }

    public Block Clone() => (Block)MemberwiseClone();
}

/// <summary>One converted page (Python: <c>document.Page</c>).</summary>
public sealed class Page
{
    public required int Width { get; set; }
    public required int Height { get; set; }
    public required List<Seg> Segs { get; set; }
    public required List<Block> Blocks { get; set; }
    /// <summary>"text", "ocr" or "hybrid".</summary>
    public required string Source { get; set; }
    /// <summary>Degrees the page image was turned to read it upright.</summary>
    public int Rotation { get; set; }
    public Dictionary<string, double> Timings { get; set; } = [];
    public string Html { get; set; } = "";
    /// <summary>Pixels per inch of the page image its boxes are in (0: unknown).</summary>
    public double Dpi { get; set; }
    /// <summary>Shrike spans (strike / underline) found on this page.</summary>
    public List<object> Marks { get; set; } = [];
    /// <summary>The text layer's raw characters (unturned, unrotated pages) when the page was loaded with them.</summary>
    public object? ShrikeRaw { get; set; }
    /// <summary>Tight boxes (pixels) of the layer's math-font glyphs, for the marks filter.</summary>
    public object? MathBoxes { get; set; }

    /// <summary>Not in Python: the page-type model's verdict on the upright page (<see cref="NanoOcrOptions.ClassifyPages"/>).</summary>
    public Routing.PageTypePrediction? Type { get; set; }

    /// <summary>Not in Python: the page image as it was read (PDF pages rendered), when
    /// <see cref="NanoOcrOptions.KeepImages"/> is on.</summary>
    public Imaging.GrayImage? Image { get; set; }

    /// <summary>Not in Python: page-level table signals (ruled grids no table block covers, table-like lines outside
    /// table blocks), when <see cref="NanoOcrOptions.TableQuality"/> is on.</summary>
    public Tables.PageTableEvidence? TableEvidence { get; set; }
}

/// <summary>Box helpers (document.union and the numpy idioms around boxes).</summary>
public static class Box
{
    /// <summary><c>document.union</c>: the box covering all boxes (float32 min / max).</summary>
    public static float[] Union(IEnumerable<float[]> boxes)
    {
        float x0 = float.PositiveInfinity, y0 = float.PositiveInfinity, x1 = float.NegativeInfinity, y1 = float.NegativeInfinity;
        bool any = false;
        foreach (float[] b in boxes)
        {
            any = true;
            x0 = MathF.Min(x0, b[0]);
            y0 = MathF.Min(y0, b[1]);
            x1 = MathF.Max(x1, b[2]);
            y1 = MathF.Max(y1, b[3]);
        }

        // numpy raises on an empty reduction; so does this.
        return any ? [x0, y0, x1, y1] : throw new ArgumentException("union of no boxes");
    }

    /// <summary><c>np.asarray(b, np.float32).copy()</c>.</summary>
    public static float[] Copy(float[] b) => (float[])b.Clone();

    public static float[] Of(double x0, double y0, double x1, double y1) => [(float)x0, (float)y0, (float)x1, (float)y1];
}
