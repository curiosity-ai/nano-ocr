using System.Runtime.CompilerServices;
using NanoOcr.Imaging;

namespace NanoOcr.Routing;

// Ported from PicoOCR (pico/ in this repository, Apache-2.0): pico/src/PicoOcr/Routing/PageRouter.cs.

/// <summary>A page on its way to a recognizer: NanoOCR's reading (with the page image when
/// <see cref="NanoOcrOptions.KeepImages"/> is on) and its category.</summary>
/// <param name="Ocr">NanoOCR's result for the page.</param>
/// <param name="Classification">The page's category and the signals behind it.</param>
public sealed record RoutedPage(OcrPage Ocr, PageClassification Classification)
{
    /// <summary>The input file (empty for in-memory input).</summary>
    public string InputPath => Ocr.InputPath;

    /// <summary>Zero-based page (or frame) index in the input.</summary>
    public int PageIndex => Ocr.Index;

    /// <summary>The page's category.</summary>
    public PageCategory Category => Classification.Category;

    /// <summary>The page image as it was read, when <see cref="NanoOcrOptions.KeepImages"/> is on.</summary>
    public GrayImage? Image => Ocr.Page.Image;
}

/// <summary>A routed page and what its recognizer returned.</summary>
/// <typeparam name="TOutput">The recognizers' common output type.</typeparam>
/// <param name="Page">The page, its reading and its category.</param>
/// <param name="Route">The route taken: the index of the matching <c>When</c>, in the order they were added, or -1 for the fallback.</param>
/// <param name="Output">The recognizer's output.</param>
public sealed record RoutedResult<TOutput>(RoutedPage Page, int Route, TOutput Output)
{
    /// <summary>Whether no route matched and the fallback ran.</summary>
    public bool UsedFallback => Route < 0;
}

/// <summary>
/// Reads each page with NanoOCR, classifies it (<see cref="PageClassifier"/> by default), and hands it to the recognizer
/// registered for its category — NanoOCR's own reading for printed text and tables, say, and a heavier engine
/// (PaddleOCR-VL) for handwriting — falling back to a default for anything else. <see cref="PageRouting"/> says which
/// engine each category should go to.
/// </summary>
/// <remarks>
/// <code>
/// var nano = new NanoOCR(new NanoOcrOptions { ClassifyPages = true, KeepImages = true });
/// var router = new PageRouter&lt;string&gt;(nano)
///     .When(PageCategory.PrintedText, page => page.Ocr.Markdown)
///     .When(c => PageRouting.Recommend(c).Engine == OcrEngine.PaddleOcrVL, page => paddle.Parse(page.Image!).ToMarkdown())
///     .When(c => PageRouting.Recommend(c).Engine == OcrEngine.Florence2, page => florence.Read(page.Image!))
///     .Otherwise(page => page.Ocr.Markdown);
/// foreach (RoutedResult&lt;string&gt; r in router.Route("scan.pdf")) { … }
/// </code>
/// Routes are tried in the order they were added and the first match runs. Without
/// <see cref="Otherwise(Func{RoutedPage, TOutput})"/>, a page no route takes throws. The router adds no threads of its own.
/// </remarks>
/// <typeparam name="TOutput">The recognizers' common output type.</typeparam>
public sealed class PageRouter<TOutput>
{
    private readonly NanoOCR _ocr;
    private readonly Func<OcrPage, PageClassification> _classify;
    private readonly List<(Func<PageClassification, bool> Match, Func<RoutedPage, CancellationToken, ValueTask<TOutput>> Run)> _routes = [];
    private Func<RoutedPage, CancellationToken, ValueTask<TOutput>>? _fallback;

    /// <summary>A router classifying with <see cref="PageClassifier"/> and the given thresholds. With
    /// <see cref="NanoOcrOptions.ClassifyPages"/> on, pages are classified by the page-type model.</summary>
    public PageRouter(NanoOCR ocr, PageClassifierOptions? options = null)
        : this(ocr, r => PageClassifier.Classify(r, options))
    {
    }

    /// <summary>A router with a classifier of your own.</summary>
    public PageRouter(NanoOCR ocr, Func<OcrPage, PageClassification> classify)
    {
        _ocr = ocr;
        _classify = classify;
    }

    /// <summary>Sends pages of <paramref name="category"/> to <paramref name="recognizer"/>.</summary>
    public PageRouter<TOutput> When(PageCategory category, Func<RoutedPage, TOutput> recognizer) =>
        When(c => c.Category == category, recognizer);

    /// <summary>Sends pages of <paramref name="category"/> to an asynchronous <paramref name="recognizer"/>.</summary>
    public PageRouter<TOutput> When(PageCategory category, Func<RoutedPage, CancellationToken, ValueTask<TOutput>> recognizer) =>
        When(c => c.Category == category, recognizer);

    /// <summary>Sends pages whose classification matches <paramref name="match"/> to <paramref name="recognizer"/>.</summary>
    public PageRouter<TOutput> When(Func<PageClassification, bool> match, Func<RoutedPage, TOutput> recognizer) =>
        When(match, Sync(recognizer));

    /// <summary>Sends pages whose classification matches <paramref name="match"/> to an asynchronous <paramref name="recognizer"/>.</summary>
    public PageRouter<TOutput> When(Func<PageClassification, bool> match, Func<RoutedPage, CancellationToken, ValueTask<TOutput>> recognizer)
    {
        ArgumentNullException.ThrowIfNull(match);
        ArgumentNullException.ThrowIfNull(recognizer);
        _routes.Add((match, recognizer));
        return this;
    }

    /// <summary>The recognizer for pages no route takes.</summary>
    public PageRouter<TOutput> Otherwise(Func<RoutedPage, TOutput> fallback) => Otherwise(Sync(fallback));

    /// <summary>The asynchronous recognizer for pages no route takes.</summary>
    public PageRouter<TOutput> Otherwise(Func<RoutedPage, CancellationToken, ValueTask<TOutput>> fallback)
    {
        ArgumentNullException.ThrowIfNull(fallback);
        _fallback = fallback;
        return this;
    }

    /// <summary>Classifies a page without recognizing it.</summary>
    public PageClassification Classify(OcrPage result) => _classify(result);

    /// <summary>Routes every page of a file (PDF or image).</summary>
    public IEnumerable<RoutedResult<TOutput>> Route(string input, int maxPages = 0)
    {
        foreach (OcrPage r in _ocr.Convert(input, maxPages)) yield return Wait(Run(r, CancellationToken.None));
    }

    /// <summary>Routes an in-memory grayscale page.</summary>
    public RoutedResult<TOutput> Route(GrayImage image, double dpi = 0) => Wait(Run(_ocr.ConvertImage(image, dpi), CancellationToken.None));

    /// <summary>Routes every page of a file, awaiting asynchronous recognizers (NanoOCR's reading runs on the calling thread
    /// between them).</summary>
    public async IAsyncEnumerable<RoutedResult<TOutput>> RouteAsync(string input, int maxPages = 0,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        foreach (OcrPage r in _ocr.Convert(input, maxPages))
        {
            cancellationToken.ThrowIfCancellationRequested();
            yield return await Run(r, cancellationToken).ConfigureAwait(false);
        }
    }

    private async ValueTask<RoutedResult<TOutput>> Run(OcrPage result, CancellationToken ct)
    {
        var page = new RoutedPage(result, _classify(result));
        for (int i = 0; i < _routes.Count; i++)
            if (_routes[i].Match(page.Classification))
                return new(page, i, await _routes[i].Run(page, ct).ConfigureAwait(false));
        if (_fallback is null)
            throw new InvalidOperationException(
                $"No route for {page.InputPath} page {page.PageIndex + 1} ({page.Category}: {page.Classification.Reason}) and no fallback; add Otherwise(…).");
        return new(page, -1, await _fallback(page, ct).ConfigureAwait(false));
    }

    private static Func<RoutedPage, CancellationToken, ValueTask<TOutput>> Sync(Func<RoutedPage, TOutput> f)
    {
        ArgumentNullException.ThrowIfNull(f);
        return (p, _) => ValueTask.FromResult(f(p));
    }

    private static RoutedResult<TOutput> Wait(ValueTask<RoutedResult<TOutput>> task) =>
        task.IsCompletedSuccessfully ? task.Result : task.AsTask().GetAwaiter().GetResult();
}
