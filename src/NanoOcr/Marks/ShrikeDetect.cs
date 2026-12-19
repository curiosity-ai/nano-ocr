using System.Collections.Concurrent;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>
/// Port of <c>shrike/detect.py</c>, the parts the pipeline reaches with its defaults: <c>load_model</c>, and
/// <c>detect(src, pages=[index], model, mode="text", raw=...)</c> on PDF pages that are not wholly OCR
/// (<c>Converter._marks</c>; <c>MYNA_MARKS_SCAN</c> is off by default, so image inputs and the scan path never reach
/// shrike). In "text" mode no region is read by OCR, so a page's spans are <see cref="PageSpans"/> of the words and rules
/// <c>extract.extract_page</c> reads (ported in <c>Text/</c>, which builds the <see cref="ShrikePage"/>).
/// </summary>
/// <remarks>
/// Not ported (unreachable with default options): <c>scan_regions</c> / <c>page_mode</c> (auto mode), the image path
/// (<c>scan.py</c>, <c>detect_image</c>, <c>as_pdf</c>), <c>textcheck.py</c> and <c>words.py</c>. detect()'s check that the page
/// index is inside the document (a ValueError) is the caller's: the pipeline only passes pages it is converting.
/// </remarks>
public static partial class ShrikeDetect
{
    private static readonly ConcurrentDictionary<string, ShrikeModel> Models = new(StringComparer.Ordinal);

    /// <summary><c>detect.load_model(path)</c> (<c>lru_cache</c>: one model per path).</summary>
    public static ShrikeModel LoadModel(string path) => Models.GetOrAdd(path, ShrikeModel.Load);

    /// <summary>
    /// <c>detect(src, pages=[index], model=model, mode="text", raw={index: raw})</c> for one page. <paramref name="page"/>
    /// is <c>extract_page</c>'s result, or null when <c>page_words</c> returns early (the raw answers hold no rule: nothing
    /// can be marked).
    /// </summary>
    public static List<ShrikeSpan> DetectText(int index, ShrikePage? page, ShrikeModel model) =>
        page is null ? [] : PageSpans(index, page.Words, page.Rules, page.Width, model);

    /// <summary>
    /// Port of <c>detect._page_spans</c>: the model's predictions over the page's words, as runs of marked words on one
    /// line, each a <see cref="ShrikeSpan"/> (bbox and word boxes rounded to 0.01 pt).
    /// </summary>
    public static List<ShrikeSpan> PageSpans(int index, IReadOnlyList<ShrikeWord> wl, IReadOnlyList<ShrikeRule> rules, double pageWidth,
        ShrikeModel model)
    {
        var @out = new List<ShrikeSpan>();
        if (wl.Count == 0) return @out;
        var preds = model.Predict(ShrikeFeatures.PageFeatures(wl, rules, pageWidth));
        foreach (var (kind, run) in ShrikeApply.Runs(wl, preds))
        {
            var ws = run.Select(j => wl[j]).ToList();
            var (left, right) = ShrikeApply.Context(wl, run);
            double x0 = ws[0].X0, y0 = ws[0].Y0, x1 = ws[0].X1, y1 = ws[0].Y1;
            foreach (ShrikeWord w in ws.Skip(1))
            {
                if (w.X0 < x0) x0 = w.X0;
                if (w.Y0 < y0) y0 = w.Y0;
                if (w.X1 > x1) x1 = w.X1;
                if (w.Y1 > y1) y1 = w.Y1;
            }

            @out.Add(new ShrikeSpan
            {
                Page = index,
                Kind = kind == "strike" ? "strike" : "underline",
                Text = string.Join(" ", ws.Select(w => w.Text)),
                Bbox = [Py.Round(x0, 2), Py.Round(y0, 2), Py.Round(x1, 2), Py.Round(y1, 2)],
                Source = ws[0].Img != 0 ? "image" : "text",
                Left = left,
                Right = right,
                GlueLeft = ws[0].GlueLeft,
                GlueRight = ws[^1].GlueRight,
                Words = [.. ws.Select(w => new ShrikeSpanWord(w.Text, [Py.Round(w.X0, 2), Py.Round(w.Y0, 2), Py.Round(w.X1, 2), Py.Round(w.Y1, 2)]))],
            });
        }

        return @out;
    }
}
