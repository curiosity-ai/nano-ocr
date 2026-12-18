namespace MynaOcr.Imaging;

/// <summary>
/// The OpenCV functions the pipeline calls, named after <c>cv2</c> and reproducing the bytes the
/// <c>opencv-python-headless</c> 4.14 wheel computes (see <c>Imaging/README.md</c> for the list, the code paths each
/// follows — OpenCV's own or the wheel's Intel IPP — and the tests that pin them).
/// </summary>
public static partial class Cv
{
    /// <summary><c>cv2.resize(src, (width, height), interpolation=…)</c> on an 8-bit image.</summary>
    public static GrayImage Resize(GrayImage src, int width, int height, Interpolation interpolation) =>
        CvResize.Resize(src, width, height, interpolation);

    /// <summary><c>cv2.resize(src, (width, height), interpolation=…)</c> on a float32 image.</summary>
    public static FloatImage Resize(FloatImage src, int width, int height, Interpolation interpolation) =>
        CvResize.Resize(src, width, height, interpolation);

    /// <summary>
    /// <c>cv2.getRotationMatrix2D((cx, cy), angle, scale)</c>: the 2×3 forward matrix, row-major — OpenCV's
    /// <c>getRotationMatrix2D_</c>: the centre is a <c>Point2f</c> (narrowed to float), <c>angle·(π/180)</c>.
    /// </summary>
    public static double[] GetRotationMatrix2D(double cx, double cy, double angle, double scale)
    {
        double x = (float)cx, y = (float)cy;
        angle *= Math.PI / 180;
        double alpha = Math.Cos(angle) * scale;
        double beta = Math.Sin(angle) * scale;
        return [alpha, beta, ((1 - alpha) * x) - (beta * y), -beta, alpha, (beta * x) + ((1 - alpha) * y)];
    }

    /// <summary>
    /// <c>cv2.warpAffine(src, M, (w, h), flags=INTER_LINEAR, borderMode=BORDER_REPLICATE)</c> with the output the size
    /// of the input (the only form the pipeline uses).
    /// </summary>
    public static GrayImage WarpAffineReplicate(GrayImage src, double[] m) => WarpAffineLinear(src, m, src.Width, src.Height, replicate: true, 0);

    /// <summary><c>cv2.connectedComponents(image, connectivity)</c>: (n, labels).</summary>
    public static (int Count, int[] Labels) ConnectedComponents(GrayImage image, int connectivity)
    {
        ConnectedComponents.Result r = Imaging.ConnectedComponents.WithStats(image.Pixels.AsSpan(0, image.Width * image.Height), image.Width, image.Height, connectivity);
        return (r.Count, r.Labels);
    }

    /// <summary><c>cv2.connectedComponentsWithStats(image, connectivity)</c>.</summary>
    public static ConnectedComponents.Result ConnectedComponentsWithStats(GrayImage image, int connectivity) =>
        Imaging.ConnectedComponents.WithStats(image.Pixels.AsSpan(0, image.Width * image.Height), image.Width, image.Height, connectivity);

    /// <summary><c>cv2.imread(path, IMREAD_GRAYSCALE)</c> (the first page of a TIFF); null when it cannot be read.</summary>
    public static GrayImage? ImreadGrayscale(string path)
    {
        try
        {
            List<GrayImage> pages = ImageIO.Decode(File.ReadAllBytes(path));
            return pages.Count > 0 ? pages[0] : null;
        }
        catch (IOException)
        {
            return null;
        }
    }
}
