namespace NanoOcr;

/// <summary>
/// What the math reader reads of a text layer's characters (Python: <c>pdfpage.Chars</c>, the fields
/// <c>mathread.py</c> and the pipeline's math helpers touch). The text-layer area's own <c>Chars</c> implements this,
/// or wraps itself in a <see cref="MathChars"/>. Mapping, index <c>i</c> of the page's characters:
/// <list type="table">
/// <item><term><see cref="Text"/></term><description><c>chars.text[i]</c> (one character, possibly a surrogate pair or empty)</description></item>
/// <item><term><see cref="Font"/></term><description><c>chars.font[i] if chars.font else ""</c> (null font names read as "")</description></item>
/// <item><term><see cref="HasFonts"/></term><description><c>bool(chars.font)</c> (the list is not empty)</description></item>
/// <item><term><see cref="Flags"/></term><description><c>int(chars.flags[i]) if len(chars.flags) else 0</c></description></item>
/// <item><term><see cref="Size"/></term><description><c>chars.size[i]</c> (float32 pixels)</description></item>
/// <item><term><see cref="Tight"/></term><description><c>chars.tight[i]</c>, x0 y0 x1 y1 (float32 pixels)</description></item>
/// <item><term><see cref="OriginX"/>, <see cref="OriginY"/></term><description><c>chars.origin[i]</c> (float32, NaN: none)</description></item>
/// <item><term><see cref="Generated"/></term><description><c>chars.generated[i]</c> (the text layer put the character in)</description></item>
/// <item><term><see cref="Invisible"/></term><description><c>chars.invisible[i]</c></description></item>
/// </list>
/// </summary>
public interface IMathChars
{
    int Count { get; }
    string Text(int i);
    bool HasFonts { get; }
    string Font(int i);
    int Flags(int i);
    float Size(int i);
    ReadOnlySpan<float> Tight(int i);
    float OriginX(int i);
    float OriginY(int i);
    bool Generated(int i);
    bool Invisible(int i);
}

/// <summary>An <see cref="IMathChars"/> over plain arrays (tight: [N*4], origin: [N*2]; empty fonts / flags: none).</summary>
public sealed class MathChars(
    IReadOnlyList<string> text, IReadOnlyList<string?> font, int[] flags, float[] size, float[] tight, float[] origin,
    bool[] generated, bool[] invisible) : IMathChars
{
    public int Count => text.Count;
    public string Text(int i) => text[i];
    public bool HasFonts => font.Count > 0;
    public string Font(int i) => font.Count > 0 ? font[i] ?? "" : "";
    public int Flags(int i) => flags.Length > 0 ? flags[i] : 0;
    public float Size(int i) => size[i];
    public ReadOnlySpan<float> Tight(int i) => tight.AsSpan(4 * i, 4);
    public float OriginX(int i) => origin[2 * i];
    public float OriginY(int i) => origin[2 * i + 1];
    public bool Generated(int i) => generated[i];
    public bool Invisible(int i) => invisible[i];
}
