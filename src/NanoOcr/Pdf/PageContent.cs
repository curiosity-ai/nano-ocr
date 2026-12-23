using XRay.Pdf.Content;
using XRay.Pdf.Fonts;
using XRay.Pdf.Graphics;
using XRay.Pdf.Objects;

namespace NanoOcr.Pdf;

internal enum PageObjectKind { Text, Path, Image, Form }

internal enum PathPointKind { Move, Line, Curve }

/// <summary>A point of a path in the path's own space; a curve is three points (two controls, the end).</summary>
internal readonly record struct PathPoint(PathPointKind Kind, float X, float Y, bool Close);

/// <summary>Something a page or a form XObject paints. Boxes are in the page's default user space, whatever form the object is in.</summary>
internal abstract class PageObject
{
    public abstract PageObjectKind Kind { get; }

    /// <summary>The bounding box in page space (y up).</summary>
    public RectF Rect;
}

internal sealed class ImageObject : PageObject
{
    public override PageObjectKind Kind => PageObjectKind.Image;
}

internal sealed class FormObject : PageObject
{
    public override PageObjectKind Kind => PageObjectKind.Form;
    public List<PageObject> Children { get; } = [];
}

internal sealed class PathObject : PageObject
{
    public override PageObjectKind Kind => PageObjectKind.Path;
    public required List<PathPoint> Points { get; init; }
    public bool Stroke { get; init; }
    /// <summary>The line width as the content sets it (not scaled by the transformation matrix).</summary>
    public float LineWidth { get; init; }
    public bool Dashed { get; init; }
    public int FillColor { get; init; }
    public int StrokeColor { get; init; }
    public int FillAlpha { get; init; }
    public int StrokeAlpha { get; init; }
}

/// <summary>A marked-content level: <c>ActualText</c> (null when the property list has none) and the property list's identity
/// (null for <c>BMC</c>).</summary>
internal sealed record ContentMark(object? Properties, string? ActualText);

/// <summary>A character of a <see cref="TextObject"/>, or (<see cref="IsKerning"/>) the adjustment between two of its strings.</summary>
/// <param name="Code">The character code, or <see cref="TextObject.NoCode"/>.</param>
/// <param name="X">The origin in the text object's space; for a kerning, its number (thousandths of the font size).</param>
/// <param name="Y">The origin in the text object's space.</param>
internal readonly record struct TextItem(uint Code, float X, float Y)
{
    public bool IsKerning => Code == TextObject.NoCode;
    public PointF Origin => new(X, Y);
}

/// <summary>What one text-showing operator paints: PDFium's <c>CPDF_TextObject</c>.</summary>
internal sealed class TextObject : PageObject
{
    public const uint NoCode = 0xFFFFFFFF;

    public override PageObjectKind Kind => PageObjectKind.Text;
    public required FontFacts Font { get; init; }
    public required float FontSize { get; init; }
    public required float CharSpace { get; init; }
    public required MatrixF Matrix { get; init; }
    /// <summary>The transformation of the form the text is in, the identity on the page itself.</summary>
    public required MatrixF FormMatrix { get; init; }
    public required int RenderMode { get; init; }
    public required int FillColor { get; init; }
    public required ContentMark[] Marks { get; init; }
    public List<TextItem> Items { get; } = [];
    public int CharCount { get; set; }

    /// <summary>The text objects of the same page or form, and this one's place among them.</summary>
    public required List<TextObject> Siblings { get; init; }
    public required int Index { get; init; }

    public PointF Position => new(Matrix.E, Matrix.F);

    /// <summary>The font size along the line.</summary>
    public float FontSizeH => Math.Abs(MathF.Sqrt(Matrix.A * Matrix.A + Matrix.B * Matrix.B) * FontSize);

    /// <summary>The advance of a code, in text space: the vertical one in vertical writing.</summary>
    public float CharWidth(uint code) => (Font.IsVertical ? Font.Get(code).VerticalAdvance : Font.Get(code).Width) * (FontSize / 1000);
}

/// <summary>The page's objects in painting order, as PDFium lists them: one text object per text-showing operator.</summary>
internal sealed class PageContent : ContentProcessor
{
    private sealed class Scope(List<PageObject> objects, MatrixF form)
    {
        public readonly List<PageObject> Objects = objects;
        public readonly MatrixF Form = form;
        public readonly List<TextObject> Texts = [];
        public readonly List<ContentMark> Marks = [];
        public ContentMark[]? Snapshot = [];
    }

    private readonly FontFactsCache _fonts;
    private readonly ColorReader _colors = new();
    private readonly Stack<Scope> _scopes = new();
    private Scope _scope;
    private TextObject? _text;
    private Matrix _inverse;
    private float _lineWidth;
    private int _string = -1;
    private int _budget = MaxItems;

    /// <summary>
    /// How many characters, path points and images of a page are kept. A small file can ask for hundreds of millions through forms
    /// that draw forms; the densest pages (maps, wiring diagrams) stay well under this. What comes after it is not in the text layer; the
    /// page is drawn whole.
    /// </summary>
    public const int MaxItems = 1_000_000;

    private PageContent(FontFactsCache fonts)
    {
        _fonts = fonts;
        Objects = [];
        _scope = new Scope(Objects, MatrixF.Identity);
    }

    /// <summary>The page's own objects; a form holds its content's.</summary>
    public List<PageObject> Objects { get; }

    /// <summary>
    /// Hidden optional content is left out: the page is drawn without it. Its characters would otherwise sit in the text layer where the
    /// rendered page shows something else.
    /// </summary>
    public override ContentEvents Events =>
        ContentEvents.Operators | ContentEvents.Glyphs | ContentEvents.Paths | ContentEvents.Images | ContentEvents.Forms | ContentEvents.MarkedContent;

    public static PageContent Read(XRay.Pdf.PdfPage page, FontFactsCache fonts)
    {
        var content = new PageContent(fonts);
        page.ProcessContent(content, PdfDocument.Limits);
        content.EndText();
        return content;
    }

    public override void VisitOperator(in ContentOperator op, ContentContext context) => EndText();

    public override void ShowGlyph(in GlyphEvent glyph, ContentContext context)
    {
        if (glyph.IsHidden || glyph.Font is not { } font || --_budget < 0) return;
        if (_text is null) BeginText(font, context);
        TextObject text = _text!;
        _ = text.Font.Get(glyph, context);   // while the glyph is at hand: a Type 3 glyph is measured by running it
        // a TJ array's strings are separate items, with the numbers between them
        if (glyph.SourceIndex == 0 && _string >= 0) text.Items.Add(new TextItem(TextObject.NoCode, (float)glyph.Adjustment, 0));
        _string = 0;
        global::XRay.Pdf.Graphics.PathPoint device = glyph.DeviceOrigin;
        global::XRay.Pdf.Graphics.PathPoint o = _inverse.Transform(device.X, device.Y);
        text.Items.Add(new TextItem(glyph.CharacterCode, (float)o.X, (float)o.Y));
        text.CharCount++;
    }

    private void BeginText(PdfFont font, ContentContext context)
    {
        ref readonly GraphicsState s = ref context.State;
        FontFacts facts = _fonts.Get(font);
        // [Th 0 0 1 0 rise] x Tm x CTM: the space the items' origins are in, before the font size
        Matrix m = new Matrix(s.HorizontalScaling, 0, 0, 1, 0, s.TextRise) * context.TextMatrix * s.Ctm;
        if (!m.TryInvert(out _inverse)) _inverse = Matrix.CreateTranslation(-m.E, -m.F);
        int mode = font is PdfType3Font ? 0 : (int)s.TextRenderingMode;
        _lineWidth = mode is 1 or 2 or 5 or 6 ? MatrixF.From(s.Ctm).Distance((float)s.LineWidth) / 2 : 0;
        _text = new TextObject
        {
            Font = facts,
            FontSize = (float)s.FontSize,
            CharSpace = (float)s.CharacterSpacing,
            Matrix = MatrixF.From(m),
            FormMatrix = _scope.Form,
            RenderMode = mode,
            FillColor = _colors.Rgb(s.FillColor),
            Marks = _scope.Snapshot ??= [.. _scope.Marks],
            Siblings = _scope.Texts,
            Index = _scope.Texts.Count,
        };
        _string = -1;
    }

    private void EndText()
    {
        if (_text is not { } t) return;
        _text = null;
        t.Rect = Bounds(t).Inflated(_lineWidth);
        _scope.Texts.Add(t);
        _scope.Objects.Add(t);
    }

    // CPDF_TextObject::CalcPositionDataInternal
    private static RectF Bounds(TextObject t)
    {
        float minX = 10000f, maxX = -10000f, minY = 10000f, maxY = -10000f, fs = t.FontSize;
        foreach (TextItem item in t.Items)
        {
            if (item.IsKerning) continue;
            FontFacts.Glyph g = t.Font.Get(item.Code);
            float l = item.X + g.Left * fs / 1000, r = item.X + g.Right * fs / 1000;
            float b = item.Y + g.Bottom * fs / 1000, p = item.Y + g.Top * fs / 1000;
            minX = Math.Min(minX, Math.Min(l, r));
            maxX = Math.Max(maxX, Math.Max(l, r));
            minY = Math.Min(minY, Math.Min(b, p));
            maxY = Math.Max(maxY, Math.Max(b, p));
        }

        return t.Matrix.Transform(new RectF(minX, minY, maxX, maxY));
    }

    public override void PaintPath(in PathEvent path, ContentContext context)
    {
        if (path.IsHidden || path.Paint == PathPaint.None || _budget < path.Path.Points.Length) return;
        _budget -= path.Path.Points.Length;
        ref readonly GraphicsState s = ref context.State;
        List<PathPoint>? pts = Points(path.Path, s.LineCap == LineCap.Round);
        if (pts is null) return;
        bool stroke = path.Paint is PathPaint.Stroke or PathPaint.FillAndStroke;
        _scope.Objects.Add(new PathObject
        {
            Points = pts,
            Stroke = stroke,
            LineWidth = (float)s.LineWidth,
            Dashed = !s.DashArray.IsEmpty,
            FillColor = _colors.Rgb(s.FillColor),
            StrokeColor = _colors.Rgb(s.StrokeColor),
            FillAlpha = (int)(s.FillAlpha * 255),
            StrokeAlpha = (int)(s.StrokeAlpha * 255),
            Rect = PathBounds.Of(pts, stroke, (float)s.LineWidth, MatrixF.From(s.Ctm)),
        });
    }

    // CPDF_StreamContentParser::AddPathPoint / AddPathObject: a closed subpath ends with a line back to its start; a lone point paints nothing
    private static List<PathPoint>? Points(PathView path, bool roundCap)
    {
        var pts = new List<PathPoint>(path.Points.Length + 1);
        ReadOnlySpan<global::XRay.Pdf.Graphics.PathPoint> src = path.Points;
        int k = 0;
        (float X, float Y) start = default;
        foreach (PathVerb verb in path.Verbs)
        {
            switch (verb)
            {
                case PathVerb.MoveTo:
                    start = ((float)src[k].X, (float)src[k].Y);
                    pts.Add(new PathPoint(PathPointKind.Move, start.X, start.Y, false));
                    k++;
                    break;
                case PathVerb.LineTo:
                    pts.Add(new PathPoint(PathPointKind.Line, (float)src[k].X, (float)src[k].Y, false));
                    k++;
                    break;
                case PathVerb.CubicTo:
                    for (int j = 0; j < 3; j++, k++) pts.Add(new PathPoint(PathPointKind.Curve, (float)src[k].X, (float)src[k].Y, false));
                    break;
                case PathVerb.QuadTo:
                    k += 2;
                    break;
                case PathVerb.Close when pts.Count > 0:
                    PathPoint last = pts[^1];
                    if (last.X != start.X || last.Y != start.Y) pts.Add(new PathPoint(PathPointKind.Line, start.X, start.Y, true));
                    else pts[^1] = last with { Close = true };
                    break;
            }
        }

        if (pts.Count == 1)
        {
            if (!pts[0].Close || !roundCap) return null;
            pts[0] = pts[0] with { Close = false };
            pts.Add(new PathPoint(PathPointKind.Line, pts[0].X, pts[0].Y, true));
        }

        if (pts.Count > 0 && pts[^1] is { Kind: PathPointKind.Move, Close: false }) pts.RemoveAt(pts.Count - 1);
        return pts.Count == 0 ? null : pts;
    }

    public override void PaintImage(in ImageEvent image, ContentContext context)
    {
        if (image.IsHidden || --_budget < 0) return;
        _scope.Objects.Add(new ImageObject { Rect = MatrixF.From(image.Ctm).Transform(new RectF(0, 0, 1, 1)) });
    }

    public override ContentVisit BeginForm(in FormEvent form, ContentContext context)
    {
        if (form.IsHidden || _budget <= 0) return ContentVisit.Skip;
        var f = new FormObject();
        _scope.Objects.Add(f);
        _scopes.Push(_scope);
        _scope = new Scope(f.Children, MatrixF.From(context.State.Ctm));
        return ContentVisit.Enter;
    }

    public override void EndForm(in FormEvent form, ContentContext context)
    {
        EndText();
        var box = (FormObject)_scopes.Peek().Objects[^1];
        for (int i = 0; i < box.Children.Count; i++) box.Rect = i == 0 ? box.Children[0].Rect : box.Rect.Union(box.Children[i].Rect);
        _scope = _scopes.Pop();
    }

    public override void BeginMarkedContent(in MarkedContentEvent mc, ContentContext context)
    {
        CosDictionary? props = mc.Properties ?? (mc.InlineProperties.Kind == ContentOperandKind.Dictionary ? mc.InlineProperties.ToCosObject() as CosDictionary : null);
        string? actual = props is not null && props.TryGetValue(ActualTextKey, out CosObject? v) && context.Document.Resolve(v) is CosString s ? s.DecodeText() : null;
        _scope.Marks.Add(new ContentMark(props, actual));
        _scope.Snapshot = null;
    }

    public override void EndMarkedContent(in MarkedContentEvent mc, ContentContext context)
    {
        if (_scope.Marks.Count == 0) return;
        _scope.Marks.RemoveAt(_scope.Marks.Count - 1);
        _scope.Snapshot = null;
    }

    private static readonly CosName ActualTextKey = new("ActualText");
}

/// <summary>Colours as 0xRRGGBB.</summary>
internal sealed class ColorReader
{
    private static readonly ColorConversion ToRgb = new() { Target = DeviceColorModel.Rgb };
    private readonly Dictionary<PdfColor, int> _seen = [];

    public int Rgb(in PdfColor color)
    {
        if (_seen.TryGetValue(color, out int rgb)) return rgb;
        Span<float> c = stackalloc float[3];
        try
        {
            Convert(color.ColorSpace, color.Components, c, 0);
        }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException or FormatException)
        {
            c.Clear();   // a broken colour space reads as black
        }

        rgb = Byte(c[0]) << 16 | Byte(c[1]) << 8 | Byte(c[2]);
        if (_seen.Count < 4096) _seen[color] = rgb;
        return rgb;
    }

    private static int Byte(float v) => (int)(Math.Clamp(v, 0f, 1f) * 255 + 0.5f);

    private static void Convert(PdfColorSpace space, ReadOnlySpan<float> c, Span<float> rgb, int depth)
    {
        if (depth > 8) return;
        switch (space)
        {
            case PdfIndexedColorSpace indexed:
            {
                PdfColorSpace b = indexed.Base;
                ReadOnlySpan<byte> table = indexed.GetLookup().Span;
                int n = b.ComponentCount, at = Math.Clamp((int)(c.IsEmpty ? 0 : c[0]), 0, indexed.HighValue) * n;
                Span<float> v = stackalloc float[n];
                for (int i = 0; i < n; i++)
                {
                    ComponentRange r = b.GetComponentRange(i);
                    float t = at + i < table.Length ? table[at + i] / 255f : 0;
                    v[i] = (float)(r.Minimum + t * (r.Maximum - r.Minimum));
                }

                Convert(b, v, rgb, depth + 1);
                return;
            }

            case PdfSeparationColorSpace { IsAll: true }:
                rgb.Fill(1 - (c.IsEmpty ? 0 : c[0]));
                return;
            case PdfSeparationColorSpace s:
                Tint(s.TintTransform, s.Alternate, c, rgb, depth);
                return;
            case PdfDeviceNColorSpace d:
                Tint(d.TintTransform, d.Alternate, c, rgb, depth);
                return;
            case PdfPatternColorSpace p:
                // a pattern has no one colour: an uncoloured one has its own, a coloured one reads as PDFium's light grey
                if (p.Underlying is { } under && c.Length == under.ComponentCount) Convert(under, c, rgb, depth + 1);
                else rgb.Fill(0xBF / 255f);
                return;
            default:
                IColorConverter k = ManagedColorManagement.Default.CreateConverter(space, ToRgb);
                if (c.Length < k.InputCount) return;
                k.Convert(c, rgb, 1);
                return;
        }
    }

    private static void Tint(PdfFunction? f, PdfColorSpace alternate, ReadOnlySpan<float> c, Span<float> rgb, int depth)
    {
        if (f is null || f.OutputCount > 32) return;
        Span<float> v = stackalloc float[Math.Max(f.OutputCount, alternate.ComponentCount)];
        v.Clear();
        f.Evaluate(c, v[..f.OutputCount]);
        Convert(alternate, v[..alternate.ComponentCount], rgb, depth + 1);
    }
}
