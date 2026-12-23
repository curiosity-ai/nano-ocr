using System.Collections.Concurrent;
using NanoOcr.Core;
using NanoOcr.Imaging;
using NanoOcr.Onnx;
using NanoOcr.Pipeline;

namespace NanoOcr;

public sealed partial class Converter
{
    /// <summary>An image file's frame read as <see cref="Convert"/> reads it (marks included), on this converter.</summary>
    private Page ImageFramePage(string path, int index, GrayImage frame, double dpi)
    {
        Page page = PageFromImage(frame);
        page.Dpi = dpi;
        if (Options.KeepImages) page.Image = frame;
        if (Marks is not null) RunMarks(index, page, null);
        return page;
    }

    /// <summary>A page of an open PDF read as <see cref="Convert"/> reads it (marks included), on this converter.</summary>
    private Page ReadPdfPage(Pdf.PdfDocument pdf, int index)
    {
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        RenderedPage pg = PdfPage.LoadPage(pdf, index, PipelineOps.Dpi, keepShrikeRaw: Marks is not null);
        ShrikeRaw? raw = pg.Chars.ShrikeRaw;
        Page page = PageFromLoaded(pg, Ms(t0));
        page.ShrikeRaw = null;   // used below, not kept with the page
        if (Options.KeepImages) page.Image = _lastImage;
        _lastImage = null;
        var (wPt, hPt) = pg.PageSize;
        page.Dpi = 72.0 * System.Math.Max(page.Width, page.Height) / System.Math.Max(System.Math.Max(wPt, hPt), 1e-6);
        if (Marks is not null) RunMarks(index, page, raw);
        return page;
    }

    /// <summary>
    /// Reads many files with pages read concurrently: <paramref name="workers"/> pages at a time, each on a converter of
    /// its own (the converters share their model sessions) with <c>workers / pages</c> kernel threads (at least one). A
    /// PDF's pages are drawn and read concurrently, documents opened in turn as workers come free; image files are decoded
    /// and read concurrently. Every page reads exactly as <see cref="Convert"/> reads it. Results come in input order, each
    /// file's pages in page order, or the file's error.
    /// </summary>
    internal static IEnumerable<(string Path, List<(int Index, Page Page)>? Pages, Exception? Error)> ConvertMany(
        Pool pool, IReadOnlyList<string> paths, int maxPages, int workers, CancellationToken cancel = default)
    {
        workers = System.Math.Max(1, workers);
        // the units of work, to size each page's kernel threads
        int units = 0;
        foreach (string p in paths)
        {
            try
            {
                if (PipelineOps.IsPdf(p))
                {
                    using var d = Pdf.PdfDocument.Open(p);
                    units += maxPages > 0 ? System.Math.Min(maxPages, d.PageCount) : d.PageCount;
                }
                else
                {
                    units++;
                }
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                units++;   // reported when the file is read
            }
        }

        int kernel = System.Math.Max(1, workers / System.Math.Max(1, System.Math.Min(units, workers)));
        workers = System.Math.Min(workers, System.Math.Max(1, units));
        var convs = new Converter[workers];
        convs[0] = pool.Rent();   // the first opens the shared sessions
        Parallel.For(1, workers, w => convs[w] = pool.Rent());
        using var queue = new BlockingCollection<Action<Converter>>();
        var threads = new List<Thread>();
        for (int w = 0; w < workers; w++)
        {
            Converter c = convs[w];
            var th = new Thread(() =>
            {
                using (Parallelism.Use(new ParallelOptions { MaxDegreeOfParallelism = kernel, CancellationToken = cancel }))
                {
                    foreach (Action<Converter> item in queue.GetConsumingEnumerable()) item(c);
                }
            }) { IsBackground = true, Name = $"nano-page-{w}" };
            threads.Add(th);
            th.Start();
        }

        Task<Page> Enqueue(Func<Converter, Page> work)
        {
            var tcs = new TaskCompletionSource<Page>(TaskCreationOptions.RunContinuationsAsynchronously);
            queue.Add(c =>
            {
                if (cancel.IsCancellationRequested)
                {
                    tcs.TrySetCanceled(cancel);
                    return;
                }

                try
                {
                    tcs.TrySetResult(work(c));
                }
                catch (Exception e)
                {
                    tcs.TrySetException(e);
                }
            });
            return tcs.Task;
        }

        // image files: decoded and read on the workers; PDFs: opened on one thread, in input order; their pages are drawn and read on the workers
        var files = new Task<List<(int, Page)>>[paths.Count];
        var pdfs = new List<(int File, TaskCompletionSource<List<(int, Page)>> Done)>();
        // the larger files of each window of inputs first, so that a big page does not run alone at the end
        int window = 8 * workers;
        static long SizeOf(string p)
        {
            try
            {
                return new FileInfo(p).Length;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                return 0;
            }
        }

        int[] issue = [.. Enumerable.Range(0, paths.Count).OrderBy(f => f / window).ThenByDescending(f => SizeOf(paths[f])).ThenBy(f => f)];
        foreach (int f in issue)
        {
            string path = paths[f];
            if (SafeIsPdf(path))
            {
                var done = new TaskCompletionSource<List<(int, Page)>>(TaskCreationOptions.RunContinuationsAsynchronously);
                pdfs.Add((f, done));
                files[f] = done.Task;
                continue;
            }

            var tcs = new TaskCompletionSource<List<(int, Page)>>(TaskCreationOptions.RunContinuationsAsynchronously);
            files[f] = tcs.Task;
            queue.Add(c =>
            {
                try
                {
                    double dpi = ImageReader.ImageDpi(path);
                    List<GrayImage> frames = ImageReader.TiffFrames(path) ?? [ImageReader.ReadImage(path)];
                    int n = maxPages > 0 ? System.Math.Min(maxPages, frames.Count) : frames.Count;
                    if (n <= 1)
                    {
                        tcs.TrySetResult(n == 0 ? [] : [(0, c.ImageFramePage(path, 0, frames[0], dpi))]);
                        return;
                    }

                    var pages = new Task<Page>[n];
                    for (int i = 0; i < n; i++)
                    {
                        int k = i;
                        pages[k] = Enqueue(cc => cc.ImageFramePage(path, k, frames[k], dpi));
                    }

                    Task.WhenAll(pages).ContinueWith(all =>
                    {
                        if (all.IsFaulted) tcs.TrySetException(all.Exception!.InnerExceptions);
                        else if (all.IsCanceled) tcs.TrySetCanceled();
                        else tcs.TrySetResult([.. all.Result.Select((p, i) => (i, p))]);
                    }, TaskScheduler.Default);
                }
                catch (Exception e)
                {
                    tcs.TrySetException(e);
                }
            });
        }

        // at most one page more than the workers is waiting at a time, so that documents open one after another as they are needed
        using var ahead = new SemaphoreSlim(workers + 1);
        Thread? loader = null;
        pdfs.Sort((a, b) => a.File.CompareTo(b.File));   // documents in input order
        if (pdfs.Count > 0)
        {
            loader = new Thread(() =>
            {
                foreach (var (f, done) in pdfs) ReadPdf(paths[f], done);
            }) { IsBackground = true, Name = "nano-pdf-loader" };
            loader.Start();
        }

        void ReadPdf(string path, TaskCompletionSource<List<(int, Page)>> done)
        {
            Pdf.PdfDocument? pdf = null;
            var pages = new List<Task<Page>>();
            Exception? error = null;
            try
            {
                pdf = Pdf.PdfDocument.Open(path);
                int n = maxPages > 0 ? System.Math.Min(maxPages, pdf.PageCount) : pdf.PageCount;
                for (int i = 0; i < n; i++)
                {
                    ahead.Wait(cancel);
                    Pdf.PdfDocument doc = pdf;
                    int k = i;
                    Task<Page> t = Enqueue(c => c.ReadPdfPage(doc, k));
                    pages.Add(t);
                    t.ContinueWith(_ => ahead.Release(), CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
                }
            }
            catch (Exception e)
            {
                error = e;
            }

            Task.WhenAll(pages).ContinueWith(all =>
            {
                pdf?.Dispose();
                if (error is not null) done.TrySetException(error);
                else if (all.IsFaulted) done.TrySetException(all.Exception!.InnerExceptions);
                else if (all.IsCanceled) done.TrySetCanceled(cancel);
                else done.TrySetResult([.. all.Result.Select((p, i) => (i, p))]);
            }, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        }

        try
        {
            for (int f = 0; f < paths.Count; f++)
            {
                List<(int, Page)>? res = null;
                Exception? err = null;
                try
                {
                    res = files[f].GetAwaiter().GetResult();
                }
                catch (Exception e) when (e is not OutOfMemoryException)
                {
                    err = e;
                }

                yield return (paths[f], res, err);
            }
        }
        finally
        {
            loader?.Join();
            queue.CompleteAdding();
            foreach (Thread th in threads) th.Join();
            foreach (Converter c in convs) pool.Return(c);
        }
    }

    /// <summary>Converters for <see cref="ConvertMany"/>, kept between calls, sharing one set of model sessions.</summary>
    internal sealed class Pool(NanoOcrOptions options)
    {
        private readonly ConcurrentBag<Converter> _idle = [];
        private readonly NanoOcrOptions _o = Shared(options);
        private readonly string _models = ModelLocator.Resolve(options);

        private static NanoOcrOptions Shared(NanoOcrOptions options)
        {
            NanoOcrOptions o = options.Clone();
            o.Provider ??= new ModelProvider { ShareSessions = true };
            return o;
        }

        public Converter Rent() => _idle.TryTake(out Converter? c) ? c : new Converter(_models, _o);

        public void Return(Converter c) => _idle.Add(c);
    }

    private static bool SafeIsPdf(string path)
    {
        try
        {
            return PipelineOps.IsPdf(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }
}
