using System.Text;
using MynaOcr.Core;
using MynaOcr.Imaging;
using MynaOcr.Pipeline;

namespace MynaOcr;

/// <summary>
/// Port of <c>export.py</c>: a converted page as JSON with boxes (<see cref="PageJson"/>), as an overlay image
/// (<c>Overlay</c>) and as a searchable PDF (<c>SearchablePdf</c>).
/// </summary>
public static partial class Export
{
    /// <summary><c>export.COLOURS</c>: block outline colour (RGB) by label.</summary>
    public static readonly IReadOnlyDictionary<string, (byte R, byte G, byte B)> Colours = new Dictionary<string, (byte, byte, byte)>
    {
        ["text"] = (0, 120, 255), ["table"] = (230, 0, 0), ["heading"] = (0, 170, 0), ["page_furniture"] = (160, 0, 200),
        ["list"] = (255, 140, 0), ["caption"] = (0, 170, 170), ["footnote"] = (120, 80, 0), ["equation"] = (255, 0, 180),
        ["figure"] = (90, 90, 90), ["code"] = (60, 60, 160), ["form"] = (200, 120, 0),
    };

    /// <summary><c>export.DEFAULT_DPI</c>: for pages whose resolution is unknown (an image file that declares none).</summary>
    public const double DefaultDpi = 200.0;

    // Python's min(a, b) / max(a, b): the first argument unless the second is strictly smaller / larger
    private static double PyMin(double a, double b) => b < a ? b : a;
    private static double PyMax(double a, double b) => b > a ? b : a;

    /// <summary>Port of <c>export._norm</c>: [x0, y0, x1, y1] with x0 &lt;= x1, y0 &lt;= y1 (right-to-left OCR words come with x0 &gt; x1).</summary>
    internal static (double X0, double Y0, double X1, double Y1) Norm(float[] b)
    {
        double x0 = b[0], y0 = b[1], x1 = b[2], y1 = b[3];
        return (PyMin(x0, x1), PyMin(y0, y1), PyMax(x0, x1), PyMax(y0, y1));
    }

    /// <summary>
    /// Port of <c>export._visual</c>: a word as drawn, left to right: right-to-left runs reversed and the run order reversed
    /// (digits and Latin inside an Arabic / Hebrew word keep their own order).
    /// </summary>
    internal static string Visual(string text)
    {
        int[] cps = Py.CodePoints(text);
        bool any = false;
        foreach (int c in cps)
            if (PyUnicode.Bidirectional(c) is "R" or "AL")
            {
                any = true;
                break;
            }

        if (!any) return text;
        var runs = new List<(List<int> Cps, bool Rtl)>();
        var cur = new List<int>();
        bool? curRtl = null;
        foreach (int c in cps)
        {
            string bd = PyUnicode.Bidirectional(c);
            bool r = bd is "R" or "AL" or "NSM" || (bd is "ON" or "CS" or "WS" && curRtl != false);
            if (cur.Count > 0 && r != curRtl)
            {
                runs.Add((cur, curRtl!.Value));
                cur = [];
            }

            cur.Add(c);
            curRtl = r;
        }

        if (cur.Count > 0) runs.Add((cur, curRtl!.Value));
        var sb = new StringBuilder(text.Length);
        for (int k = runs.Count - 1; k >= 0; k--)
        {
            var (run, rtl) = runs[k];
            if (rtl) run.Reverse();
            foreach (int c in run) sb.Append(char.ConvertFromUtf32(c));
        }

        return sb.ToString();
    }

    /// <summary>Port of <c>export._box</c>: {"px", "norm", "pt"} of a box.</summary>
    private static PyDict BoxJson(float[] b, int w, int h, double dpi)
    {
        var (x0, y0, x1, y1) = Norm(b);
        double[] v = [x0, y0, x1, y1];
        int[] n = [w, h, w, h];
        double pt = 72.0 / dpi;
        var px = new List<object?>(4);
        var norm = new List<object?>(4);
        var pts = new List<object?>(4);
        for (int i = 0; i < 4; i++)
        {
            px.Add(Py.Round(v[i], 1));
            norm.Add(Py.Round(PyMin(1.0, PyMax(0.0, v[i] / n[i])), 5));
            pts.Add(Py.Round(v[i] * pt, 2));
        }

        return new PyDict { { "px", px }, { "norm", norm }, { "pt", pts } };
    }

    /// <summary>Port of <c>export.resolution</c>: <paramref name="dpi"/> when given (and non-zero), else the page's own, else <see cref="DefaultDpi"/>.</summary>
    public static double Resolution(Page page, double? dpi = null) =>
        dpi is double d && d != 0 ? d : page.Dpi != 0 ? page.Dpi : DefaultDpi;

    /// <summary>
    /// Port of <c>export.page_json</c>: a page as a JSON-ready dict {index, width, height, dpi, source, rotation, blocks,
    /// lines, html}. Write it with <see cref="PyJson.Dumps"/>.
    /// </summary>
    public static PyDict PageJson(Page page, int index = 0, double? dpi = null)
    {
        double res = Resolution(page, dpi);
        int w = page.Width, h = page.Height;
        var inBlock = new Dictionary<int, int>();
        for (int bi = 0; bi < page.Blocks.Count; bi++)
            foreach (int si in page.Blocks[bi].Segs)
                inBlock[si] = bi;
        var lines = new List<object?>(page.Segs.Count);
        for (int si = 0; si < page.Segs.Count; si++)
        {
            Seg s = page.Segs[si];
            var words = new List<object?>(s.Words.Count);
            foreach (Word wd in s.Words)
                words.Add(new PyDict { { "box", BoxJson(wd.Box, w, h, res) }, { "text", wd.Text } });
            lines.Add(new PyDict
            {
                { "id", si }, { "block", inBlock.TryGetValue(si, out int b) ? b : null }, { "box", BoxJson(s.Box, w, h, res) },
                { "text", s.Text }, { "conf", Py.Round((double)s.Conf, 4) }, { "direction", s.Quarter >= 0 ? s.Quarter * 90 : null },
                { "source", s.Source }, { "words", words },
            });
        }

        var blocks = new List<object?>(page.Blocks.Count);
        for (int bi = 0; bi < page.Blocks.Count; bi++)
        {
            Block bl = page.Blocks[bi];
            var d = new PyDict
            {
                { "id", bi }, { "order", bi }, { "label", bl.Label }, { "box", BoxJson(bl.Box, w, h, res) },
                { "lines", bl.Segs.Select(i => (object?)i).ToList() },
                { "text", string.Join(" ", PyUnicode.Split(Render.BlockText(page, bl.Segs))) },
            };
            if (!string.IsNullOrEmpty(bl.Html)) d.Add("html", bl.Html);
            blocks.Add(d);
        }

        return new PyDict
        {
            { "index", index }, { "width", w }, { "height", h }, { "dpi", res }, { "source", page.Source }, { "rotation", page.Rotation },
            { "blocks", blocks }, { "lines", lines }, { "html", page.Html },
        };
    }

    /// <summary>
    /// <c>cli._convert_one</c>'s <c>OUT/&lt;name&gt;.json</c>: <c>json.dumps({"file": str(path), "pages": [page_json(p, k)
    /// ...]}, ensure_ascii=False, indent=1)</c>.
    /// </summary>
    public static string DocumentJson(string file, IReadOnlyList<Page> pages)
    {
        var list = new List<object?>(pages.Count);
        for (int k = 0; k < pages.Count; k++) list.Add(PageJson(pages[k], k));
        return PyJson.Dumps(new PyDict { { "file", file }, { "pages", list } }, 1);
    }

    /// <summary><c>cli._convert_one</c>'s <c>OUT/&lt;name&gt;.html</c>: the pages' HTML joined by newlines.</summary>
    public static string DocumentHtml(IEnumerable<Page> pages) => string.Join("\n", pages.Select(p => p.Html));

    /// <summary>The page image at the page's size: <paramref name="gray"/> itself, or <c>cv2.resize(gray, (W, H), INTER_AREA)</c>.</summary>
    internal static GrayImage AtPageSize(GrayImage gray, Page page) =>
        gray.Width == page.Width && gray.Height == page.Height ? gray : CvResize.Resize(gray, page.Width, page.Height, Interpolation.Area);
}
