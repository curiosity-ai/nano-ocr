using MynaOcr.Imaging;
using MynaOcr.Pipeline;

namespace MynaOcr;

/// <summary>An RGB image, 8 bits per channel, row-major (Python: a <c>uint8 [H, W, 3]</c> array).</summary>
public sealed record RgbImage(int Width, int Height, byte[] Pixels);

public static partial class Export
{
    /// <summary>
    /// Port of <c>export.overlay(page, gray)</c>: the page image (resized to the page with INTER_AREA when it differs) as
    /// RGB, each line's box in thin grey and each block's box in its label's colour with "<c>index label</c>" written above
    /// it, drawn as OpenCV draws them (<see cref="CvDraw"/>: <c>cv2.rectangle</c> and <c>cv2.putText</c> with the Hershey
    /// simplex font, antialiased).
    /// </summary>
    public static RgbImage Overlay(Page page, GrayImage gray)
    {
        int h = page.Height, w = page.Width;
        GrayImage g = AtPageSize(gray, page);
        var im = new byte[w * h * 3];   // BGR while drawing, as cv2 holds it
        for (int i = 0; i < w * h; i++) im[3 * i] = im[3 * i + 1] = im[3 * i + 2] = g.Pixels[i];
        var d = new CvDraw(im, w, h);
        int t = (int)Math.Max(1, Py.Round(Math.Max(w, h) / 1400.0));
        foreach (Seg s in page.Segs)
        {
            var (x0, y0, x1, y1) = Norm(s.Box);
            d.Rectangle(Pi(x0), Pi(y0), Pi(x1), Pi(y1), (170, 170, 170), 1);
        }

        for (int bi = 0; bi < page.Blocks.Count; bi++)
        {
            Block bl = page.Blocks[bi];
            var (r, gg, b) = Colours.TryGetValue(bl.Label, out var c) ? c : ((byte)0, (byte)0, (byte)0);
            int x0 = Pi(bl.Box[0]), y0 = Pi(bl.Box[1]), x1 = Pi(bl.Box[2]), y1 = Pi(bl.Box[3]);
            d.Rectangle(x0, y0, x1, y1, (b, gg, r), 2 * t);
            d.PutText($"{bi} {bl.Label}", x0 + 2, Math.Max(12, y0 - 4), 0.45 * t, (b, gg, r), t, CvDraw.LineAA);
        }

        for (int i = 0; i < w * h; i++) (im[3 * i], im[3 * i + 2]) = (im[3 * i + 2], im[3 * i]);   // BGR -> RGB
        return new RgbImage(w, h, im);
    }

    // int(round(v)): Python's round of a float, ties to even
    private static int Pi(double v) => (int)Py.Round(v);
}
