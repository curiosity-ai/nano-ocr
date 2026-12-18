using MynaOcr.Imaging;

namespace MynaOcr;

/// <summary>
/// Port of <c>pyramid.py</c>: one INTER_AREA downscale of a page to <see cref="Base"/> (long side) kept for the current
/// image; callers that need the page at most that size read it from there (a smaller size is a downscale of the
/// downscale, exactly as the Python computes it — it is not the same bytes as a resize of the full page).
/// </summary>
public static class Pyramid
{
    /// <summary><c>BASE</c>.</summary>
    public const int Base = 2000;

    /// <summary><c>ON</c> (<c>MYNA_PYRAMID</c> defaults to on).</summary>
    public const bool On = true;

    private static readonly Lock Gate = new();
    private static (GrayImage Key, GrayImage G, double S)? _cache;

    /// <summary><c>base(gray)</c>: (the page at most <see cref="Base"/> long, its scale), cached for this image object.</summary>
    public static (GrayImage G, double S) BaseOf(GrayImage gray)
    {
        lock (Gate)
        {
            if (_cache is { } c && ReferenceEquals(c.Key, gray)) return (c.G, c.S);
        }

        int h = gray.Height, w = gray.Width;
        double s = Math.Min(1.0, Base / (double)Math.Max(h, w));
        GrayImage g = s < 1 ? Cv.Resize(gray, Math.Max(1, (int)(w * s)), Math.Max(1, (int)(h * s)), Interpolation.Area) : gray;
        lock (Gate)
        {
            _cache = (gray, g, s);
        }

        return (g, s);
    }

    /// <summary><c>area(gray, (w, h))</c>: gray resized to (w, h) with INTER_AREA, from the cached base when the target is no larger.</summary>
    public static GrayImage Area(GrayImage gray, int w, int h)
    {
        if (On && Math.Max(w, h) < Math.Max(gray.Width, gray.Height))
        {
            var (g, s) = BaseOf(gray);
            if (s < 1 && Math.Max(w, h) <= Math.Max(g.Width, g.Height))
            {
                return g.Width == w && g.Height == h ? g : Cv.Resize(g, w, h, Interpolation.Area);
            }
        }

        return Cv.Resize(gray, w, h, Interpolation.Area);
    }
}
