using NanoOcr.Pdf;
using Xunit;

namespace PicoOcr.Tests;

/// <summary>The two ways PDFium's builds read a line of as many Latin runs as Hebrew ones: NanoOCR's reference from the right, PicoOCR's
/// from the left.</summary>
public class BidiTests
{
    private static int[] Code(string line) => [.. line.Select(c => (int)c)];

    [Theory]
    [InlineData(true, new[] { 0, 2, 3, 5, 6 })]
    [InlineData(false, new[] { 6, 5, 3, 2, 0 })]
    public void ATieIsReadFromTheLeftOnRequest(bool tiesLeft, int[] starts)
    {
        // as drawn, from left to right: a number, a Latin word and a Hebrew one
        (List<Bidi.Segment> runs, bool rightToLeft) = Bidi.Segments(Code("12 Ab \u05D1\u05D0"), tiesLeft);
        Assert.Equal(!tiesLeft, rightToLeft);
        Assert.Equal(starts, runs.Select(r => r.Start));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALineOfMoreHebrewIsReadFromTheRight(bool tiesLeft)
    {
        (List<Bidi.Segment> runs, bool rightToLeft) = Bidi.Segments(Code("\u05D1\u05D0 Ab \u05D3\u05D2"), tiesLeft);
        Assert.True(rightToLeft);
        Assert.Equal([6, 5, 3, 2, 0], runs.Select(r => r.Start));
    }
}
