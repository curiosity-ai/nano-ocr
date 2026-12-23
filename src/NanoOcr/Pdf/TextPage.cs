using System.Buffers;
using System.Text;
using NanoOcr.Core;

namespace NanoOcr.Pdf;

/// <summary>How a text-page character came to be.</summary>
internal enum TextCharType
{
    Normal,
    /// <summary>A space or line end the text page put in; no glyph.</summary>
    Generated,
    /// <summary>The font states no Unicode for the code; the code stands for it.</summary>
    NotUnicode,
    /// <summary>A hyphen at a line end whose word goes on in the next line (Unicode U+0002).</summary>
    Hyphen,
    /// <summary>Part of a ligature, of a right-to-left run or of an ActualText.</summary>
    Piece,
}

/// <summary>A character of the text layer. Coordinates are the page's default user space (y up).</summary>
internal struct TextChar
{
    /// <summary>The character code, <see cref="TextObject.NoCode"/> for none.</summary>
    public uint Code;
    /// <summary>The Unicode code point.</summary>
    public int Unicode;
    /// <summary>The code point the line's text holds: <see cref="Unicode"/>, or U+FFFE for a hyphen and an unknown character.</summary>
    public int Buffer;
    public TextCharType Type;
    public PointF Origin;
    public RectF Box;
    public TextObject? Text;
    public MatrixF Matrix;

    public readonly float FontSize => Text?.FontSize ?? 1f;
}

/// <summary>
/// The page's text layer, character by character and in reading order. A port of PDFium's <c>CPDF_TextPage</c>
/// (core/fpdftext/cpdf_textpage.cpp, chromium/6462; BSD-3-Clause, see NOTICE) over <see cref="PageContent"/>: the pipeline's rules were
/// fitted to the characters it returns, so the same spaces and line ends are put in, a line's text objects are ordered the same way,
/// doubled text is dropped, a word hyphenated at a line end is marked with U+0002 and right-to-left runs come in reading order.
/// <para>What differs, on purpose:</para>
/// <list type="bullet">
/// <item>Everything is computed in the page's space. PDFium compares the boxes of text inside form XObjects in each form's own space,
/// which mixes coordinates that have nothing to do with each other.</item>
/// <item>Characters are Unicode code points. PDFium cuts what lies outside the basic plane.</item>
/// <item>A right-to-left run is normalized with NFKC (presentation forms become letters). PDFium's table also takes the accents off
/// Latin letters.</item>
/// <item>Character origins keep the fractions of the font's widths; PDFium rounds each width to a thousandth of the font size first.</item>
/// </list>
/// </summary>
internal sealed class TextPage
{
    private enum Orientation { Unknown, Horizontal, Vertical }
    private enum Insert { None, Space, LineBreak, Hyphen }
    private enum MarkState { Pass, Done, Delay }

    private const float SizeEpsilon = 0.01f;

    private readonly float _pageWidth, _pageHeight;
    private readonly MatrixF _display;
    private readonly List<TextChar> _chars = [];
    private readonly List<int> _buffer = [];
    private readonly List<TextChar> _line = [];
    private readonly List<TextObject> _pending = [];
    private readonly bool _tiesLeft;
    private Orientation _lineDirection;
    private TextObject? _previous;
    private RectF _lineRect;

    /// <param name="objects">The page's objects.</param>
    /// <param name="display">The transform from page space to a page of whole points as displayed (y down).</param>
    /// <param name="width">The page's width as displayed.</param>
    /// <param name="height">The page's height as displayed.</param>
    /// <param name="tiesLeft">Whether a line with as many left-to-right runs as right-to-left ones is read from the left, as PDFium's build
    /// 8100 does; build 6462 reads it from the right.</param>
    public TextPage(List<PageObject> objects, MatrixF display, float width, float height, bool tiesLeft = false)
    {
        (_display, _pageWidth, _pageHeight, _tiesLeft) = (display, width, height, tiesLeft);
        if (objects.Count == 0) return;
        _lineDirection = FindDirection(objects);
        Add(objects);
        foreach (TextObject t in _pending) Process(t);
        _pending.Clear();
        CloseLine();
    }

    public List<TextChar> Chars => _chars;

    /// <summary>The font box: the advance wide, from the font's descent to its ascent (<c>GetLooseBounds</c>).</summary>
    public static RectF LooseBox(in TextChar c)
    {
        if (c.Text is not { } text || c.FontSize == 0) return c.Box;
        FontFacts font = text.Font;
        float size = text.FontSize;
        if (font.IsVertical)
        {
            FontFacts.Glyph g = font.Get(c.Code);
            float left = c.Origin.X + (g.VerticalX - 500) * size / 1000;
            float bottom = c.Origin.Y + g.VerticalY * size / 1000;
            return new RectF(left, bottom, left + size, bottom + g.VerticalAdvance * size / 1000);
        }

        if (font.Ascent == font.Descent) return c.Box;
        float width = c.Code == TextObject.NoCode ? 0 : c.Matrix.A * text.CharWidth(c.Code);
        float scale = c.Matrix.A * size / (font.Ascent - font.Descent);
        return new RectF(c.Origin.X, c.Origin.Y + font.Descent * scale, c.Origin.X + width, c.Origin.Y + font.Ascent * scale);
    }

    /// <summary>The boxes of a run of characters, one per text object (<c>GetRectArray</c>).</summary>
    public List<RectF> Boxes(int start, int count)
    {
        var rects = new List<RectF>();
        TextObject? of = null;
        RectF rect = default;
        bool any = false;
        for (int i = start; i < Math.Min(start + count, _chars.Count); i++)
        {
            TextChar c = _chars[i];
            if (c.Type == TextCharType.Generated || c.Box.Width < SizeEpsilon || c.Box.Height < SizeEpsilon) continue;
            if (any && of != c.Text)
            {
                rects.Add(rect);
                any = false;
            }

            of = c.Text;
            rect = any ? rect.Union(c.Box) : c.Box.Normalized();
            any = true;
        }

        if (any) rects.Add(rect);
        return rects;
    }

    private void Add(List<PageObject> objects)
    {
        foreach (PageObject o in objects)
        {
            if (o is TextObject t) Queue(t);
            else if (o is FormObject f) Add(f.Children);
        }
    }

    // FindTextlineFlowOrientation: whether the page's text covers its width or its height better
    private Orientation FindDirection(List<PageObject> objects)
    {
        int w = (int)_pageWidth, h = (int)_pageHeight;
        if (w <= 0 || h <= 0) return Orientation.Unknown;
        bool[] hMask = ArrayPool<bool>.Shared.Rent(w), vMask = ArrayPool<bool>.Shared.Rent(h);
        try
        {
            hMask.AsSpan(0, w).Clear();
            vMask.AsSpan(0, h).Clear();
            float lineHeight = 0;
            int startH = w, endH = 0, startV = h, endV = 0;
            foreach (PageObject o in objects)
            {
                if (o is not TextObject) continue;
                int minH = (int)Math.Clamp(o.Rect.Left, 0f, w), maxH = (int)Math.Clamp(o.Rect.Right, 0f, w);
                int minV = (int)Math.Clamp(o.Rect.Bottom, 0f, h), maxV = (int)Math.Clamp(o.Rect.Top, 0f, h);
                if (minH >= maxH || minV >= maxV) continue;
                hMask.AsSpan(minH, maxH - minH).Fill(true);
                vMask.AsSpan(minV, maxV - minV).Fill(true);
                (startH, endH) = (Math.Min(startH, minH), Math.Max(endH, maxH));
                (startV, endV) = (Math.Min(startV, minV), Math.Max(endV, maxV));
                if (lineHeight <= 0) lineHeight = o.Rect.Height;
            }

            int two = (int)(2 * lineHeight);
            if (endV - startV < two) return Orientation.Horizontal;
            if (endH - startH < two) return Orientation.Vertical;
            float sumH = Filled(hMask, startH, endH);
            if (sumH > 0.8f) return Orientation.Horizontal;
            float sumV = Filled(vMask, startV, endV);
            return sumH > sumV ? Orientation.Horizontal : sumH < sumV ? Orientation.Vertical : Orientation.Unknown;
        }
        finally
        {
            ArrayPool<bool>.Shared.Return(hMask);
            ArrayPool<bool>.Shared.Return(vMask);
        }
    }

    private static float Filled(bool[] mask, int start, int end) =>
        start >= end ? 0 : (float)mask.AsSpan(start, end - start).Count(true) / (end - start);

    // ProcessTextObject(obj, form matrix, list, position): the text objects of one line are held back and put in order of x
    private void Queue(TextObject t)
    {
        if (Math.Abs(t.Rect.Width) < SizeEpsilon) return;
        int count = _pending.Count;
        if (count == 0)
        {
            _pending.Add(t);
            return;
        }

        if (IsDoubled(t)) return;
        TextObject prev = _pending[count - 1];
        float prevWidth = prev.Matrix.Distance(Math.Abs(prev.Font.Advance(prev.Items[^1].Code) * prev.FontSize / 1000));
        float width = t.Matrix.Distance(Math.Abs(t.Font.Advance(t.Items[0].Code) * t.FontSize / 1000));
        float threshold = Math.Max(prevWidth, width) / 4;
        PointF at = _display.Transform(t.Position);
        if (Math.Abs(at.Y - _display.Transform(prev.Position).Y) > threshold * 2)
        {
            foreach (TextObject p in _pending) Process(p);
            _pending.Clear();
            _pending.Add(t);
            return;
        }

        int i = count;
        while (i > 0 && !(at.X >= _display.Transform(_pending[i - 1].Position).X)) i--;
        _pending.Insert(i, t);
    }

    // IsSameAsPreTextObject: the same text again over one of the five text objects before (a drawn shadow, a fake bold)
    private bool IsDoubled(TextObject t)
    {
        for (int i = t.Index - 1; i >= 0 && i >= t.Index - 5; i--)
            if (IsSame(t.Siblings[i], t)) return true;
        return false;
    }

    // IsSameTextObject
    private bool IsSame(TextObject a, TextObject b)
    {
        RectF pre = b.Rect, cur = a.Rect;
        if (pre.IsEmpty && cur.IsEmpty)
        {
            if (_chars.Count >= 2 && Math.Abs(pre.Left - cur.Left) > _chars[^2].Box.Width) return false;
        }
        else
        {
            pre = pre.Intersect(cur);
            if (pre.IsEmpty || Math.Abs(pre.Width - cur.Width) > cur.Width / 2 || b.FontSize != a.FontSize) return false;
        }

        if (a.Items.Count != b.Items.Count) return false;
        for (int i = 0; i < a.Items.Count; i++)
            if (a.Items[i].Code != b.Items[i].Code) return false;
        PointF d = a.Position - b.Position;
        float width = b.Font.Advance(b.Items[^1].Code);
        float size = Math.Max(Math.Max(pre.Height, pre.Width), b.FontSize);
        return Math.Abs(d.X) <= 0.9 * width * b.FontSize / 1000 && Math.Abs(d.Y) <= size / 8;
    }

    private static bool Printable(int c) => c is > 0x80 and < 0xFFFD or >= 0x20 and < 0x7F or > 0xFFFF;

    // PreMarkedContent: whether the text object's ActualText stands for it, or was already written
    private MarkState Marked(TextObject t, out string actual)
    {
        actual = "";
        bool exists = false;
        object? last = null;
        foreach (ContentMark mark in t.Marks)
        {
            if (mark.Properties is null) continue;
            last = mark.Properties;
            if (mark.ActualText is null) continue;
            exists = true;
            actual = mark.ActualText;
        }

        if (!exists) return MarkState.Pass;
        if (_previous is { } p && p.Marks.Length == t.Marks.Length && ReferenceEquals(p.Marks[^1].Properties, last)) return MarkState.Done;
        if (actual.Length == 0) return MarkState.Pass;
        bool known = false, shows = false;
        foreach (char c in actual) known = known || t.Font.CodeOf(c) != TextObject.NoCode;
        if (!known) return MarkState.Pass;
        foreach (int c in CodePoints(actual)) shows |= Printable(c);
        return shows ? MarkState.Delay : MarkState.Done;
    }

    // ProcessMarkedContent: the ActualText's characters, the text object's box shared out among them
    private void AddActual(TextObject t, string actual)
    {
        int[] text = CodePoints(actual);
        bool rtl = IsRightToLeft(t);
        float step = t.Rect.Width / text.Length;
        for (int k = 0; k < text.Length; k++)
        {
            int c = text[k];
            if (c <= 0x80 && !Printable(c)) c = ' ';
            if (c is >= 0xFFFD and <= 0xFFFF) continue;
            float left = rtl ? t.Rect.Right - (k + 1) * step : t.Rect.Left + k * step;
            _line.Add(new TextChar
            {
                Origin = t.Position, Unicode = c, Buffer = c, Code = c <= 0xFFFF ? t.Font.CodeOf((char)c) : TextObject.NoCode, Type = TextCharType.Piece,
                Text = t, Box = new RectF(left, t.Rect.Bottom, left + step, t.Rect.Top), Matrix = t.Matrix,
            });
        }
    }

    // ProcessTextObject(obj)
    private void Process(TextObject t)
    {
        MarkState mark = Marked(t, out string actual);
        if (mark == MarkState.Done)
        {
            _previous = t;
            return;
        }

        if (_previous is null)
        {
            _lineRect = t.Rect;
        }
        else
        {
            Insert insert = Between(t);
            _lineRect = insert == Insert.LineBreak ? t.Rect : _lineRect.Union(t.Rect);
            switch (insert)
            {
                case Insert.Space:
                    if (Generate(' ', t.FormMatrix) is { } space) _line.Add(space);
                    break;
                case Insert.LineBreak:
                    CloseLine();
                    if (_buffer.Count > 0)
                    {
                        AddGenerated('\r', t.FormMatrix);
                        AddGenerated('\n', t.FormMatrix);
                    }

                    break;
                case Insert.Hyphen:
                    if (t.CharCount == 1 && IsHyphenCode(FirstChar(t))) return;
                    while (_line.Count > 0 && _line[^1].Buffer == ' ') _line.RemoveAt(_line.Count - 1);
                    if (_line.Count > 0) _line[^1] = _line[^1] with { Unicode = 0x2, Type = TextCharType.Hyphen, Buffer = 0xFFFE };
                    break;
            }
        }

        _previous = t;
        if (mark == MarkState.Delay)
        {
            AddActual(t, actual);
            return;
        }

        AddChars(t);
    }

    private void AddChars(TextObject t)
    {
        MatrixF matrix = t.Matrix;
        FontFacts font = t.Font;
        float baseSpace = BaseSpace(t);
        bool mirrored = matrix.A * matrix.D - matrix.B * matrix.C < 0 && IsRightToLeft(t);
        int start = _line.Count;
        float spacing = 0, size = t.FontSizeH, em = t.FontSize / 1000;
        float duplicate = matrix.XDistance(0.07f * t.FontSize);
        for (int i = 0; i < t.Items.Count; i++)
        {
            TextItem item = t.Items[i];
            if (item.IsKerning)
            {
                int last = _line.Count > 0 ? _line[^1].Buffer : _buffer.Count > 0 ? _buffer[^1] : ' ';
                if (last != ' ') spacing = -size * item.X / 1000;
                continue;
            }

            if (t.CharSpace > 0.001f) spacing += matrix.Distance(t.CharSpace);
            else if (t.CharSpace < -0.001f) spacing -= matrix.Distance(Math.Abs(t.CharSpace));
            spacing -= baseSpace;
            PointF origin = matrix.Transform(item.Origin);
            if (spacing != 0 && i > 0)
            {
                uint space = font.CodeOf(' ');
                float threshold = space == TextObject.NoCode ? 0 : size * font.Get(space).Width / 1000;
                threshold = threshold > size / 3 ? 0 : threshold / 2;
                if (threshold == 0) threshold = size * Narrow(font.Advance(item.Code), 300, 500, 700) / 1000;
                if (threshold != 0 && spacing >= threshold)
                {
                    _line.Add(new TextChar
                    {
                        Unicode = ' ', Buffer = ' ', Type = TextCharType.Generated, Text = t, Code = TextObject.NoCode, Matrix = t.FormMatrix,
                        Origin = origin, Box = new RectF(origin.X, origin.Y, origin.X, origin.Y),
                    });
                }
            }

            spacing = 0;
            FontFacts.Glyph g = font.Get(item.Code);
            bool unmapped = g.Unicode.Length == 0 && item.Code != 0;
            var box = new RectF(g.Left * em + item.X, g.Bottom * em + item.Y, g.Right * em + item.X, g.Top * em + item.Y);
            if (Math.Abs(box.Top - box.Bottom) < SizeEpsilon) box.Top = box.Bottom + em;
            if (Math.Abs(box.Right - box.Left) < SizeEpsilon) box.Right = box.Left + t.CharWidth(item.Code);
            var c = new TextChar
            {
                Code = item.Code, Type = unmapped ? TextCharType.NotUnicode : TextCharType.Normal, Text = t, Origin = origin,
                Box = matrix.Transform(box), Matrix = matrix,
            };
            if (g.Unicode.Length == 0 && !unmapped)
            {
                c.Buffer = 0xFFFE;
                _line.Add(c);
                continue;
            }

            if (IsRepeated(c, duplicate))
            {
                if (i == 0 && _line.Count > 0 && _line[^1].Buffer == ' ') _line.RemoveAt(_line.Count - 1);
                continue;
            }

            if (unmapped)
            {
                _line.Add(c with { Unicode = (int)item.Code, Buffer = (int)item.Code });
                continue;
            }

            // a character beyond the first plane written as two codes
            if (g.Unicode.Length == 1 && char.IsLowSurrogate(g.Unicode[0]) && _line.Count > 0 && _line[^1] is { Buffer: >= 0xD800 and <= 0xDBFF } high)
            {
                int whole = char.ConvertToUtf32((char)high.Buffer, g.Unicode[0]);
                _line[^1] = high with { Unicode = whole, Buffer = whole, Box = high.Box.Union(c.Box) };
                continue;
            }

            if (g.Unicode.Length == 1) _line.Add(c with { Unicode = g.Unicode[0], Buffer = g.Unicode[0] == 0 ? 0xFFFE : g.Unicode[0] });
            else foreach (int u in CodePoints(g.Unicode)) _line.Add(c with { Unicode = u, Buffer = u == 0 ? 0xFFFE : u });
        }

        if (mirrored) _line.Reverse(start, _line.Count - start);
    }

    // the same character of the same font within 0.07 em of one of the last seven: drawn twice for weight
    private bool IsRepeated(in TextChar c, float distance)
    {
        for (int n = _line.Count - 1; n >= 0 && n >= _line.Count - 7; n--)
        {
            TextChar p = _line[n];
            PointF d = p.Origin - c.Origin;
            if (p.Code == c.Code && p.Text!.Font.Same(c.Text!.Font) && Math.Abs(d.X) < distance && Math.Abs(d.Y) < distance) return true;
        }

        return false;
    }

    // CalculateBaseSpace: the letter spacing every gap of the text object has, which stands for no space
    private static float BaseSpace(TextObject t)
    {
        if (t.CharSpace == 0 || t.Items.Count < 3) return 0;
        float spacing = t.Matrix.Distance(t.CharSpace), least = spacing;
        bool kerned = false;
        foreach (TextItem item in t.Items)
        {
            if (!item.IsKerning) continue;
            least = Math.Min(least, -t.FontSizeH * item.X / 1000 + spacing);
            kerned = true;
        }

        return least < 0 || (t.Items.Count == 3 && kerned) ? 0 : least;
    }

    // NormalizeThreshold
    private static float Narrow(float v, int t1, int t2, int t3) => v < t1 ? v / 2 : v < t2 ? v / 4 : v < t3 ? v / 5 : v / 6;

    private static bool IsHyphenCode(int c) => c is 0x2D or 0xAD;

    private static int FirstChar(TextObject t)
    {
        uint code = t.Items[0].Code;
        string u = t.Font.Get(code).Unicode;
        return u.Length > 0 ? CodePoints(u)[0] : (int)code;
    }

    private Orientation Direction(TextObject t)
    {
        if (t.CharCount <= 1) return _lineDirection;
        PointF a = t.Matrix.Transform(t.Items[0].Origin), b = t.Matrix.Transform(t.Items[^1].Origin);
        float dx = Math.Abs(b.X - a.X), dy = Math.Abs(b.Y - a.Y);
        if (dx <= 0.0001f && dy <= 0.0001f) return Orientation.Unknown;
        float len = MathF.Sqrt(dx * dx + dy * dy);
        bool noX = dx / len <= 0.0872f;
        if (dy / len <= 0.0872f) return noX ? _lineDirection : Orientation.Horizontal;
        return noX ? Orientation.Vertical : _lineDirection;
    }

    // IsHyphen: the text so far ends with a hyphen after a letter, and the next character goes on with the word
    private bool ContinuesHyphen(int next)
    {
        int n = _line.Count > 0 ? _line.Count : _buffer.Count;
        if (n == 0) return false;
        int At(int k) => _line.Count > 0 ? _line[k].Buffer : _buffer[k];
        int i = n - 1;
        while (i > 0 && At(i) == ' ') i--;
        if (!IsHyphenCode(At(i))) return false;
        if (i > 0 && IsAlpha(At(i - 1)) && IsAlnum(next)) return true;
        return Last() is { Type: TextCharType.Piece } p && IsHyphenCode(p.Unicode);
    }

    private static bool Scalar(int c) => c is >= 0 and < 0xD800 or > 0xDFFF and <= 0x10FFFF;
    private static int[] CodePoints(string s) => [.. s.EnumerateRunes().Select(static r => r.Value)];
    private static bool IsAlpha(int c) => Scalar(c) && PyUnicode.IsAlpha(c);
    private static bool IsAlnum(int c) => Scalar(c) && PyUnicode.IsAlnum(c);

    private TextChar? Last() => _line.Count > 0 ? _line[^1] : _chars.Count > 0 ? _chars[^1] : null;

    // ProcessInsertObject: what lies between the text object before and this one
    private Insert Between(TextObject t)
    {
        if (Last() is { Text: { } of }) _previous = of;
        TextObject prev = _previous!;
        Orientation mode = Direction(t);
        if (mode == Orientation.Unknown) mode = Direction(prev);
        TextItem last = prev.Items[^1], first = t.Items[0];
        RectF here = t.Rect, before = prev.Rect;
        int c = FirstChar(t);
        Insert newLine() => ContinuesHyphen(c) ? Insert.Hyphen : Insert.LineBreak;
        if (mode == Orientation.Horizontal && here.Height > 4.5f && before.Height > 4.5f
            && Math.Max(here.Bottom, before.Bottom) >= Math.Min(here.Top, before.Top)) return newLine();
        if (mode == Orientation.Vertical && here.Width > t.FontSize * 0.1f && before.Width > prev.FontSize * 0.1f
            && Math.Min(here.Right, _lineRect.Right) <= Math.Max(here.Left, _lineRect.Left)) return newLine();

        int lastAdvance = prev.Font.Advance(last.Code), advance = t.Font.Advance(first.Code);
        float lastWidth = Math.Abs(lastAdvance * prev.FontSize / 1000), width = Math.Abs(advance * t.FontSize / 1000);
        float threshold = Math.Max(lastWidth, width) / 4;
        MatrixF back = prev.Matrix.Inverse();
        PointF pos = back.Transform(t.Position);
        if (lastWidth < width) threshold = back.Distance(threshold);

        if (mode == Orientation.Horizontal)
        {
            bool line = false;
            if ((before.IsEmpty && before.Height > 5)
                || ((pos.Y > threshold * 2 || pos.Y < threshold * -3) && (Math.Abs(pos.Y) >= 1 || Math.Abs(pos.Y) > Math.Abs(pos.X))))
            {
                line = true;
                MatrixF m = prev.Matrix;
                if (prev.Items.Count > 1 && last.X > prev.Items[0].X && _display.A > 0.9f && _display.B < 0.1f && _display.C < 0.1f
                    && _display.D < -0.9f && m.B < 0.1f && m.C < 0.1f
                    && (new RectF(0, before.Bottom, 1000, before.Top).Contains(t.Position)
                        || new RectF(0, here.Bottom, 1000, here.Top).Contains(prev.Position))) line = false;
            }

            if (line) return newLine();
        }

        if (t.CharCount == 1 && IsHyphenCode(c) && ContinuesHyphen(c)) return Insert.Hyphen;
        if (c == ' ' || prev.Font.Get(last.Code).Unicode.EndsWith(' ')) return Insert.None;
        float gap = Narrow(Math.Max(lastAdvance, advance), 400, 700, 800);
        if (lastAdvance >= advance) gap *= Math.Abs(prev.FontSize);
        else gap = back.Distance(t.Matrix.Distance(gap * Math.Abs(t.FontSize)));
        gap /= 1000;
        // PDFium's own two sizes at which its rule is a hair too tight
        if (gap is < 1.4881f and > 1.4879f or < 1.39001f and > 1.38999f) gap *= 1.5f;
        return IsSpace(pos, last.X, width, lastWidth, gap) ? Insert.Space : Insert.None;
    }

    // GenerateSpace
    private static bool IsSpace(PointF pos, float lastPos, float width, float lastWidth, float threshold)
    {
        if (Math.Abs(lastPos + lastWidth - pos.X) <= threshold) return false;
        float limit = threshold + lastWidth, d = pos.X - lastPos;
        return Math.Abs(d) > limit || (pos.X < 0 && -limit > d) || d > width + lastWidth;
    }

    // GenerateCharInfo: after the last character, on its baseline
    private TextChar? Generate(int unicode, MatrixF form)
    {
        if (Last() is not { } prev) return null;
        int width = prev.Text is not null && prev.Code != TextObject.NoCode ? prev.Text.Font.Advance(prev.Code) : 0;
        float size = prev.Text is not null ? prev.Text.FontSize : prev.Box.Height;
        if (size == 0) size = 1;
        var o = new PointF(prev.Origin.X + width * size / 1000, prev.Origin.Y);
        return new TextChar
        {
            Code = TextObject.NoCode, Unicode = unicode, Buffer = unicode, Type = TextCharType.Generated, Origin = o,
            Box = new RectF(o.X, o.Y, o.X, o.Y), Matrix = form,
        };
    }

    private void AddGenerated(int unicode, MatrixF form)
    {
        if (Generate(unicode, form) is not { } c) return;
        _buffer.Add(unicode);
        _chars.Add(c);
    }

    private bool IsRightToLeft(TextObject t)
    {
        var text = new List<int>(t.CharCount);
        foreach (TextItem item in t.Items)
        {
            if (item.IsKerning) continue;
            int c = t.Font.FirstChar(item.Code);
            if (c != 0) text.Add(c);
        }

        return Bidi.Segments(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(text)).RightToLeft;
    }

    // CloseTempLine: runs of spaces become one, and the line's directions are put in reading order
    private void CloseLine()
    {
        if (_line.Count == 0) return;
        int k = 0;
        for (int i = 0; i < _line.Count; i++)
        {
            if (_line[i].Buffer == ' ' && k > 0 && _line[k - 1].Buffer == ' ') continue;
            _line[k++] = _line[i];
        }

        _line.RemoveRange(k, _line.Count - k);
        var text = new int[k];
        for (int i = 0; i < k; i++) text[i] = _line[i].Buffer;
        (List<Bidi.Segment> segments, bool right) = Bidi.Segments(text, _tiesLeft);
        foreach (Bidi.Segment s in segments)
        {
            if (s.Direction == Bidi.Direction.Right || (s.Direction == Bidi.Direction.Neutral && right))
            {
                right = true;
                for (int m = s.Start + s.Count - 1; m >= s.Start; m--) Emit(_line[m], true);
            }
            else
            {
                if (s.Direction != Bidi.Direction.LeftWeak) right = false;
                for (int m = s.Start; m < s.Start + s.Count; m++) Emit(_line[m], false);
            }
        }

        _line.Clear();
    }

    // AddCharInfoByLRDirection, AddCharInfoByRLDirection
    private void Emit(TextChar c, bool right)
    {
        if (c.Type != TextCharType.Hyphen && c.Unicode is 0x2 or 0x3 or 0x93 or 0x94 or 0x96 or 0x97 or 0x98 or 0xFFFE)
        {
            _chars.Add(c);
            return;
        }

        if (c.Type == TextCharType.Hyphen || !Scalar(c.Buffer))
        {
            _buffer.Add(c.Buffer);
            _chars.Add(c);
            return;
        }

        if (right)
        {
            int u = Bidi.Mirror(c.Buffer);
            foreach (Rune p in PyNormalize.Nfkc(char.ConvertFromUtf32(u)).EnumerateRunes())
            {
                _buffer.Add(p.Value);
                _chars.Add(c with { Unicode = p.Value, Buffer = p.Value, Type = c.Type is TextCharType.NotUnicode or TextCharType.Generated ? c.Type : TextCharType.Piece });
            }
        }
        else if (c.Buffer is >= 0xFB00 and <= 0xFB06)
        {
            foreach (Rune p in PyNormalize.Nfkc(char.ConvertFromUtf32(c.Buffer)).EnumerateRunes())
            {
                _buffer.Add(p.Value);
                _chars.Add(c with { Unicode = p.Value, Buffer = p.Value, Type = TextCharType.Piece });
            }
        }
        else
        {
            _buffer.Add(c.Buffer);
            _chars.Add(c);
        }
    }
}

/// <summary>PDFium's one-level reading order of a line (<c>CFX_BidiString</c>).</summary>
internal static class Bidi
{
    internal enum Direction { Neutral, Left, Right, LeftWeak }

    internal readonly record struct Segment(int Start, int Count, Direction Direction);

    /// <summary>The line's runs in reading order, and whether the line as a whole runs right to left.</summary>
    public static (List<Segment> Segments, bool RightToLeft) Segments(ReadOnlySpan<int> text, bool tiesLeft = false)
    {
        var segments = new List<Segment>();
        int start = 0;
        Direction current = Direction.Neutral;
        int left = 0, right = 0;
        for (int i = 0; i < text.Length; i++)
        {
            Direction d = Of(text[i]);
            if (d == current) continue;
            Close(i);
            (start, current) = (i, d);
        }

        Close(text.Length);
        bool rtl = right > 0 && (tiesLeft ? right > left : right >= left);
        if (rtl) segments.Reverse();
        return (segments, rtl);

        void Close(int end)
        {
            if (end == start) return;
            segments.Add(new Segment(start, end - start, current));
            if (current == Direction.Left) left++;
            else if (current == Direction.Right) right++;
        }
    }

    private static Direction Of(int c) => c < 0x80 && char.IsAsciiLetter((char)c) ? Direction.Left : PyUnicode.Bidirectional(c) switch
    {
        "L" => Direction.Left,
        "AN" or "EN" or "NSM" or "CS" or "ES" or "ET" or "BN" => Direction.LeftWeak,
        "R" or "AL" => Direction.Right,
        _ => Direction.Neutral,
    };

    /// <summary>The character's mirror image (a bracket for its counterpart), or itself.</summary>
    public static int Mirror(int c) => c <= 0xFFFF && Mirrors.TryGetValue((char)c, out char m) ? m : c;

    private static readonly Dictionary<char, char> Mirrors = Build();

    private static Dictionary<char, char> Build()
    {
        var d = new Dictionary<char, char>(Pairs.Length);
        for (int i = 0; i < Pairs.Length; i += 2) (d[Pairs[i]], d[Pairs[i + 1]]) = (Pairs[i + 1], Pairs[i]);
        return d;
    }

    // kFXTextLayoutBidiMirror (core/fxcrt/fx_unicode.cpp) as pairs
    private const string Pairs =
        "\u0028\u0029\u003C\u003E\u005B\u005D\u007B\u007D\u00AB\u00BB\u0F3A\u0F3B\u0F3C\u0F3D\u169B\u169C\u2018\u2019\u201C\u201D"
        + "\u2039\u203A\u2045\u2046\u207D\u207E\u208D\u208E\u2208\u220B\u2209\u220C\u220A\u220D\u2215\u29F5\u223C\u223D\u2243\u22CD"
        + "\u2252\u2253\u2254\u2255\u2264\u2265\u2266\u2267\u2268\u2269\u226A\u226B\u226E\u226F\u2270\u2271\u2272\u2273\u2274\u2275"
        + "\u2276\u2277\u2278\u2279\u227A\u227B\u227C\u227D\u227E\u227F\u2280\u2281\u2282\u2283\u2284\u2285\u2286\u2287\u2288\u2289"
        + "\u228A\u228B\u228F\u2290\u2291\u2292\u2298\u29B8\u22A2\u22A3\u22A6\u2ADE\u22A8\u2AE4\u22A9\u2AE3\u22AB\u2AE5\u22B0\u22B1"
        + "\u22B2\u22B3\u22B4\u22B5\u22B6\u22B7\u22C9\u22CA\u22CB\u22CC\u22D0\u22D1\u22D6\u22D7\u22D8\u22D9\u22DA\u22DB\u22DC\u22DD"
        + "\u22DE\u22DF\u22E0\u22E1\u22E2\u22E3\u22E4\u22E5\u22E6\u22E7\u22E8\u22E9\u22EA\u22EB\u22EC\u22ED\u22F0\u22F1\u22F2\u22FA"
        + "\u22F3\u22FB\u22F4\u22FC\u22F6\u22FD\u22F7\u22FE\u2308\u2309\u230A\u230B\u2329\u232A\u2768\u2769\u276A\u276B\u276C\u276D"
        + "\u276E\u276F\u2770\u2771\u2772\u2773\u2774\u2775\u27C3\u27C4\u27C5\u27C6\u27C8\u27C9\u27D5\u27D6\u27DD\u27DE\u27E2\u27E3"
        + "\u27E4\u27E5\u27E6\u27E7\u27E8\u27E9\u27EA\u27EB\u27EC\u27ED\u27EE\u27EF\u2983\u2984\u2985\u2986\u2987\u2988\u2989\u298A"
        + "\u298B\u298C\u298D\u2990\u298E\u298F\u2991\u2992\u2993\u2994\u2995\u2996\u2997\u2998\u29C0\u29C1\u29C4\u29C5\u29CF\u29D0"
        + "\u29D1\u29D2\u29D4\u29D5\u29D8\u29D9\u29DA\u29DB\u29F8\u29F9\u29FC\u29FD\u2A2B\u2A2C\u2A2D\u2A2E\u2A34\u2A35\u2A3C\u2A3D"
        + "\u2A64\u2A65\u2A79\u2A7A\u2A7D\u2A7E\u2A7F\u2A80\u2A81\u2A82\u2A83\u2A84\u2A8B\u2A8C\u2A91\u2A92\u2A93\u2A94\u2A95\u2A96"
        + "\u2A97\u2A98\u2A99\u2A9A\u2A9B\u2A9C\u2AA1\u2AA2\u2AA6\u2AA7\u2AA8\u2AA9\u2AAA\u2AAB\u2AAC\u2AAD\u2AAF\u2AB0\u2AB3\u2AB4"
        + "\u2ABB\u2ABC\u2ABD\u2ABE\u2ABF\u2AC0\u2AC1\u2AC2\u2AC3\u2AC4\u2AC5\u2AC6\u2ACD\u2ACE\u2ACF\u2AD0\u2AD1\u2AD2\u2AD3\u2AD4"
        + "\u2AD5\u2AD6\u2AEC\u2AED\u2AF7\u2AF8\u2AF9\u2AFA\u2E02\u2E03\u2E04\u2E05\u2E09\u2E0A\u2E0C\u2E0D\u2E1C\u2E1D\u2E20\u2E21"
        + "\u2E22\u2E23\u2E24\u2E25\u2E26\u2E27\u2E28\u2E29\u3008\u3009\u300A\u300B\u300C\u300D\u300E\u300F\u3010\u3011\u3014\u3015"
        + "\u3016\u3017\u3018\u3019\u301A\u301B\uFE59\uFE5A\uFE5B\uFE5C\uFE5D\uFE5E\uFE64\uFE65\uFF08\uFF09\uFF1C\uFF1E\uFF3B\uFF3D"
        + "\uFF5B\uFF5D\uFF5F\uFF60\uFF62\uFF63";
}
