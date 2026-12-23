using System.Runtime.CompilerServices;
using XRay.Pdf.Content;
using XRay.Pdf.Fonts;
using XRay.Pdf.Graphics;
using XRay.Pdf.Objects;

namespace NanoOcr.Pdf;

/// <summary>One <see cref="FontFacts"/> per font of a page.</summary>
internal sealed class FontFactsCache
{
    private readonly Dictionary<PdfFont, FontFacts> _fonts = new(ReferenceEqualityComparer.Instance);

    public FontFacts Get(PdfFont font)
    {
        if (!_fonts.TryGetValue(font, out FontFacts? facts)) _fonts[font] = facts = new FontFacts(font);
        return facts;
    }
}

/// <summary>
/// What the text layer needs to know about a font, in the form PDFium gives it (<c>CPDF_Font</c> and its subclasses): the base name and
/// flags the descriptor states, and per character code the Unicode text, the advance and the glyph's box in whole thousandths of an em.
/// Not thread safe; made per page.
/// </summary>
internal sealed class FontFacts
{
    /// <summary>A code's facts: thousandths of an em, the box relative to the origin the text is placed by (in vertical writing, the
    /// vertical origin).</summary>
    public readonly record struct Glyph(string Unicode, int Width, float Left, float Bottom, float Right, float Top, float VerticalAdvance,
        float VerticalX, float VerticalY)
    {
        public int BoxWidth => (int)(Right - Left);
    }

    private const int Symbolic = 4, NonSymbolic = 32, FixedPitch = 1, Italic = 64;

    /// <summary>PDFium's own flag for a descriptor that states every style attribute; callers of the flags mask it out or see it as PDFium
    /// reports it.</summary>
    private const int ExternalAttributes = 0x80000;

    private static readonly ConditionalWeakTable<PdfFont, StrongBox<uint>> SpaceCodes = [];
    private static readonly ConditionalWeakTable<PdfFont, Dictionary<char, uint>> MappedCodes = [];

    private readonly PdfFont _font;
    private readonly PdfSimpleFont? _simple;
    private readonly PdfType0Font? _type0;
    private readonly PdfCidFont? _cid;
    private readonly FontProgram? _program;
    private readonly bool _embedded;
    private readonly GlyphOutline _outline = new();
    private readonly Dictionary<uint, Glyph> _glyphs = [];
    private uint? _space;

    public FontFacts(PdfFont font)
    {
        _font = font;
        _simple = font as PdfSimpleFont;
        _type0 = font as PdfType0Font;
        _cid = _type0?.DescendantFont;
        PdfFontDescriptor? descriptor = _cid is not null ? _cid.Descriptor : font.Descriptor;
        CosDictionary? stated = descriptor?.Dictionary;
        (_program, _embedded) = _cid is not null ? Pick(_cid.Program, _cid.Substitute)
            : _simple is not null and not PdfType3Font ? Pick(font.Program, _simple.Substitute) : (null, false);
        IsVertical = _type0?.WritingMode == WritingMode.Vertical;

        string name = (_cid is not null ? _cid.BaseFont : font.BaseFont) ?? "";
        // a simple embedded font's subset prefix is dropped where the font is loaded; a composite font's stays
        if (_simple is not null && _embedded && name.Length > 7 && name[6] == '+') name = name[7..];
        Name = name;

        // a font without a descriptor (a standard one) is only said to be symbolic or not
        int flags = stated is not null && stated.ContainsKey(FlagsKey) ? (int)descriptor!.Flags
            : stated is null && font is PdfType3Font ? 0 : ((int)(descriptor?.Flags ?? 0) & Symbolic) != 0 && stated is null ? Symbolic : NonSymbolic;
        int stem = 0;
        if (stated is not null)
        {
            if (descriptor!.ItalicAngle < 0) flags |= Italic;
            if (stated.ContainsKey(ItalicAngleKey) && stated.ContainsKey(AscentKey) && stated.ContainsKey(DescentKey)
                && stated.ContainsKey(CapHeightKey) && stated.ContainsKey(StemVKey)) flags |= ExternalAttributes;
            stem = (int)descriptor.StemV;
            Ascent = (int)descriptor.Ascent;
            Descent = (int)descriptor.Descent;
            if (Descent > 10) Descent = -Descent;
        }

        if (_simple is not null and not PdfType3Font && !_embedded && (flags & FixedPitch) == 0 && AllWidthsEqual(_simple)) flags |= FixedPitch;
        Flags = flags;
        Weight = stem < 140 ? stem * 5 : stem * 4 + 140;
        if (font is not PdfType3Font) CheckMetrics(descriptor, stated);
    }

    /// <summary>The base font name, without the subset prefix of an embedded simple font.</summary>
    public string Name { get; }

    /// <summary>The descriptor's flags.</summary>
    public int Flags { get; }

    /// <summary>The weight the stem width stands for.</summary>
    public int Weight { get; }

    public int Ascent { get; private set; }
    public int Descent { get; private set; }
    public bool IsVertical { get; }

    public bool Same(FontFacts other) => ReferenceEquals(_font, other._font);

    public Glyph Get(uint code) => _glyphs.TryGetValue(code, out Glyph g) ? g : _glyphs[code] = Read(code, null);

    /// <summary>The facts of a glyph as it is shown: a Type 3 glyph without a stated box is measured by running its procedure.</summary>
    public Glyph Get(in GlyphEvent glyph, ContentContext context)
    {
        uint code = glyph.CharacterCode;
        if (_glyphs.TryGetValue(code, out Glyph g)) return g;
        RectF? drawn = null;
        if (_font is PdfType3Font type3)
        {
            global::XRay.Pdf.PdfRectangle b = glyph.Type3Metrics.BoundingBox;
            drawn = b.Width > 0 && b.Height > 0
                ? MatrixF.From(type3.FontMatrix).Transform(new RectF((float)b.Left, (float)b.Bottom, (float)b.Right, (float)b.Top))
                : Type3Bounds.Measure(glyph, context);
        }

        g = Read(code, drawn, glyph.CodeLength);
        return _glyphs[code] = g;
    }

    /// <summary>The first letter of a code's text, the code itself without any.</summary>
    public char FirstChar(uint code) => Get(code).Unicode is { Length: > 0 } u ? u[0] : (char)code;

    /// <summary>The advance of a code; the glyph's width where the font states none.</summary>
    public int Advance(uint code)
    {
        if (code == TextObject.NoCode) return 0;
        Glyph g = Get(code);
        return g.Width > 0 ? g.Width : Math.Max(g.BoxWidth, 0);
    }

    /// <summary>The code a character is written with, <see cref="TextObject.NoCode"/> when the font has none
    /// (<c>CPDF_Font::CharCodeFromUnicode</c>: 0 for a composite font without one).</summary>
    public uint CodeOf(char c)
    {
        if (c == ' ') return _space ??= SpaceCodes.GetValue(_font, _ => new StrongBox<uint>(Find(' '))).Value;
        return Find(c);
    }

    private uint Find(char c)
    {
        Span<char> buffer = stackalloc char[512];
        if (_simple is not null)
        {
            for (uint code = 0; code < 256; code++)
            {
                int n = _font.GetUnicode(new CharacterCode(code, 1, true), buffer, out UnicodeSource source);
                if (n > 0 && buffer[0] == c && source != UnicodeSource.Unmapped) return code;
            }

            return TextObject.NoCode;
        }

        foreach ((uint code, Glyph g) in _glyphs)
            if (g.Unicode.Length > 0 && g.Unicode[0] == c) return code;
        bool mapped = _font.Dictionary.ContainsKey(ToUnicodeKey);
        bool identity = _type0?.Encoding.IsIdentity ?? true;
        if (mapped)
        {
            if (MappedCodes.GetValue(_font, ListCodes).TryGetValue(c, out uint code)) return code;
        }

        return identity || c >= 0x80 ? 0u : c;
    }

    // the codes of a ToUnicode map cannot be listed, so every one is tried, once for a font
    private static Dictionary<char, uint> ListCodes(PdfFont font)
    {
        var codes = new Dictionary<char, uint>();
        Span<char> buffer = stackalloc char[512];
        for (uint code = 0; code < 0x10000; code++)
        {
            int n = font.GetUnicode(new CharacterCode(code, 2, true), buffer, out UnicodeSource source);
            if (n > 0 && source == UnicodeSource.ToUnicode) codes.TryAdd(buffer[0], code);
        }

        return codes;
    }

    private static (FontProgram?, bool) Pick(FontProgram? own, FontSubstitute? other) => own is not null ? (own, true) : (other?.Program, false);

    private static bool AllWidthsEqual(PdfSimpleFont font)
    {
        if (!font.Dictionary.ContainsKey(WidthsKey)) return false;
        int width = 0;
        for (int i = 0; i < 256; i++)
        {
            int w = (int)font.GetWidth((byte)i);
            if (w == 0) continue;
            if (width == 0) width = w;
            else if (width != w) return false;
        }

        return width != 0;
    }

    // CPDF_Font::CheckFontMetrics
    private void CheckMetrics(PdfFontDescriptor? descriptor, CosDictionary? stated)
    {
        double k = _program is null ? 0 : _program.FontMatrix.D * 1000;
        global::XRay.Pdf.PdfRectangle box = stated is null ? default : descriptor!.FontBBox;
        if (box is { Left: 0, Bottom: 0, Right: 0, Top: 0 } && _program is not null)
        {
            Ascent = (int)Math.Round(_program.Ascender * k);
            Descent = (int)Math.Round(_program.Descender * k);
            box = _program.FontBBox;
        }

        if (Ascent != 0 || Descent != 0) return;
        Glyph a = Get('A'), g = Get('g');
        Ascent = (int)(a.Top == a.Bottom ? box.Top : a.Top);
        Descent = (int)(g.Top == g.Bottom ? box.Bottom : g.Bottom);
    }

    private Glyph Read(uint code, RectF? drawn, int length = 0)
    {
        Span<char> buffer = stackalloc char[512];
        if (length == 0) length = _simple is not null ? 1 : code < 0x100 && _type0 is not null && !_type0.Encoding.IsIdentity ? 1 : 2;
        var character = new CharacterCode(code, length, true);
        int n = _font.GetUnicode(character, buffer, out UnicodeSource source);
        string unicode = source == UnicodeSource.Unmapped ? Implied(code) : Meant(new string(buffer[..n]));

        if (_font is PdfType3Font type3)
        {
            Matrix fm = type3.FontMatrix;
            RectF r = drawn ?? default;   // a code asked for without its glyph (the space) has no box
            int width = code < 256 ? (int)Math.Round(type3.GetWidth((byte)code) * fm.A * 1000) : 0;
            return new Glyph(unicode, width, MathF.Round(r.Left * 1000), MathF.Round(r.Bottom * 1000), MathF.Round(r.Right * 1000), MathF.Round(r.Top * 1000), 0, 0, 0);
        }

        if (_simple is not null)
        {
            var b = (byte)Math.Min(code, 255);
            int gid = _simple switch
            {
                PdfType1Font t1 => t1.GetGlyphId(b),
                PdfTrueTypeFont tt => tt.GetGlyphId(b),
                _ => 0,
            };
            RectF r = Outline(gid);
            return new Glyph(unicode, Whole(_simple.GetWidth(b)), r.Left, r.Bottom, r.Right, r.Top, 0, 0, 0);
        }

        if (_type0 is null || _cid is null) return new Glyph(unicode, 0, 0, 0, 0, 0, 0, 0, 0);
        int cid = _type0.Encoding.GetCid(character);
        RectF box = Outline(_cid.GetGlyphId(cid));
        int w = Whole(_cid.GetWidth(cid));
        if (!IsVertical) return new Glyph(unicode, w, box.Left, box.Bottom, box.Right, box.Top, 0, 0, 0);
        CidVerticalMetrics v = _cid.GetVerticalMetrics(cid);
        return new Glyph(unicode, w, box.Left, box.Bottom, box.Right, box.Top, (float)v.VerticalAdvance, (float)v.PositionX, (float)v.PositionY);
    }

    // Some maps give every character a glyph may stand for (tab, return, space and no-break space; the three hyphens): one is meant.
    // U+FFFE and U+FFFF are no characters: a map with them states nothing.
    private static string Meant(string text)
    {
        if (text.AsSpan().ContainsAny('\uFFFE', '\uFFFF')) return "";
        if (text.Length < 2) return text;
        if (string.IsNullOrWhiteSpace(text)) return " ";
        return text.AsSpan().ContainsAnyExcept('-', '\u00AD', '\u2010') ? text : "-";
    }

    // the text of a code the font maps to none, where its encoding says it: a CMap over Unicode, Windows' code page
    private string Implied(uint code)
    {
        if (_type0 is not null)
            return code is > 0 and <= 0xFFFF && _type0.Encoding.Name is { } cmap && cmap.StartsWith("Uni", StringComparison.Ordinal)
                && (cmap.Contains("UCS2", StringComparison.Ordinal) || cmap.Contains("UTF16", StringComparison.Ordinal)) ? ((char)code).ToString() : "";
        if (code is < 0x80 or > 0x9F) return "";
        char c = Windows1252[(int)code - 0x80];
        bool windows = _font.Dictionary.TryGetValue(EncodingKey, out CosObject? encoding) ? encoding is CosName name && name == WinAnsi : _font is PdfTrueTypeFont;
        return windows && c != '\0' ? c.ToString() : "";
    }

    private const string Windows1252 = "\u20AC\0\u201A\u0192\u201E\u2026\u2020\u2021\u02C6\u2030\u0160\u2039\u0152\0\u017D\0\0\u2018\u2019\u201C\u201D\u2022\u2013\u2014\u02DC\u2122\u0161\u203A\u0153\0\u017E\u0178";

    // a width as PDFium holds it: whole thousandths, the fraction cut
    private static int Whole(double width) => (int)(width + (width < 0 ? -1e-6 : 1e-6));

    /// <summary>The glyph's box over its outline's points, in whole thousandths of an em.</summary>
    private RectF Outline(int gid)
    {
        if (_program is null) return default;
        _outline.Clear();
        _program.GetOutline(gid, _outline);
        PathView path = _outline.Path;
        if (path.IsEmpty) return default;
        MatrixF m = MatrixF.From(_program.FontMatrix);
        global::XRay.Pdf.PdfRectangle b = path.Bounds;
        RectF r = m.Transform(new RectF((float)b.Left, (float)b.Bottom, (float)b.Right, (float)b.Top));
        return new RectF(MathF.Round(r.Left * 1000), MathF.Round(r.Bottom * 1000), MathF.Round(r.Right * 1000), MathF.Round(r.Top * 1000));
    }

    private static readonly CosName FlagsKey = new("Flags"), ItalicAngleKey = new("ItalicAngle"), AscentKey = new("Ascent"), DescentKey = new("Descent"),
        CapHeightKey = new("CapHeight"), StemVKey = new("StemV"), WidthsKey = new("Widths"), ToUnicodeKey = new("ToUnicode"),
        EncodingKey = new("Encoding"), WinAnsi = new("WinAnsiEncoding");
}

/// <summary>The box of what a Type 3 glyph's procedure paints, in ems.</summary>
internal sealed class Type3Bounds : ContentProcessor
{
    private readonly Matrix _toEm;
    private RectF? _box;

    private Type3Bounds(Matrix toEm) => _toEm = toEm;

    public override ContentEvents Events => ContentEvents.Paths | ContentEvents.Images;

    public static RectF Measure(in GlyphEvent glyph, ContentContext context)
    {
        if (!(glyph.TextMatrix * glyph.Ctm).TryInvert(out Matrix inverse)) return default;
        var bounds = new Type3Bounds(inverse);
        context.RunType3Glyph(glyph, bounds);
        return bounds._box ?? default;
    }

    public override ContentVisit BeginType3Glyph(in GlyphEvent glyph, ContentContext context) => ContentVisit.Enter;

    public override void PaintPath(in PathEvent path, ContentContext context)
    {
        if (path.Paint == PathPaint.None || path.Path.IsEmpty) return;
        global::XRay.Pdf.PdfRectangle b = path.Path.Bounds;
        Add(new RectF((float)b.Left, (float)b.Bottom, (float)b.Right, (float)b.Top), context.State.Ctm);
    }

    public override void PaintImage(in ImageEvent image, ContentContext context) => Add(new RectF(0, 0, 1, 1), image.Ctm);

    private void Add(RectF r, Matrix ctm)
    {
        r = MatrixF.From(ctm * _toEm).Transform(r);
        _box = _box is { } b ? b.Union(r) : r;
    }
}
