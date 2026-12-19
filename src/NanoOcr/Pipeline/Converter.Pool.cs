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
        if (Marks is not null) RunMarks(path, index, page, false);
        return page;
    }

    /// <summary>A loaded PDF page read as <see cref="Convert"/> reads it (marks included), on this converter.</summary>
    private Page LoadedPdfPage(string path, int index, RenderedPage pg, double loadMs)
    {
        Page page = PageFromLoaded(pg, loadMs);
        if (Options.KeepImages) page.Image = _lastImage;
        _lastImage = null;
        var (wPt, hPt) = pg.PageSize;
        page.Dpi = 72.0 * System.Math.Max(page.Width, page.Height) / System.Math.Max(System.Math.Max(wPt, hPt), 1e-6);
        if (Marks is not null) RunMarks(path, index, page, true);
        return page;
    }

    /// <summary>
    /// Reads many files with pages read concurrently: <paramref name="workers"/> pages at a time, each on a converter of
    /// its own (the converters share their model sessions) with <c>workers / pages</c> kernel threads (at least one). The
    /// pages of a PDF are loaded one after another on one thread, documents one at a time (each with a fresh pdfium
    /// library, as <see cref="Convert"/> opens them), and read concurrently; image files are decoded and read
    /// concurrently. Every page reads exactly as <see cref="Convert"/> reads it. Results come in input order, each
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

        // image files: decoded and read on the workers; PDFs: loaded on one thread, a document at a time, in input order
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

        Thread? loader = null;
        pdfs.Sort((a, b) => a.File.CompareTo(b.File));   // documents in input order
        if (pdfs.Count > 0)
        {
            loader = new Thread(() =>
            {
                foreach (var (f, done) in pdfs)
                {
                    try
                    {
                        done.TrySetResult(ReadPdf(paths[f]));
                    }
                    catch (Exception e)
                    {
                        done.TrySetException(e);
                    }
                }
            }) { IsBackground = true, Name = "nano-pdf-loader" };
            loader.Start();
        }

        List<(int, Page)> ReadPdf(string path)
        {
            Pdf.PdfDocument pdf;
            lock (OpenLock)
            {
                pdf = Pdf.PdfDocument.Open(path, freshLibrary: _openDocs == 0);
                _openDocs++;
            }

            var pages = new List<Task<Page>>();
            using var ahead = new SemaphoreSlim(workers + 1);
            try
            {
                int n = pdf.PageCount;
                if (maxPages > 0) n = System.Math.Min(n, maxPages);
                for (int i = 0; i < n; i++)
                {
                    ahead.Wait(cancel);
                    long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    RenderedPage pg;
                    try
                    {
                        pg = PdfPage.LoadPage(pdf, i, PipelineOps.Dpi);
                    }
                    catch
                    {
                        ahead.Release();
                        throw;
                    }

                    double loadMs = Ms(t0);
                    int k = i;
                    Task<Page> t = Enqueue(c => c.LoadedPdfPage(path, k, pg, loadMs));
                    t.ContinueWith(_ => ahead.Release(), TaskScheduler.Default);
                    pages.Add(t);
                }

                return [.. pages.Select((p, i) => (i, p.GetAwaiter().GetResult()))];
            }
            finally
            {
                // the document stays open until its last page (marks reopen the file) is read
                try
                {
                    Task.WaitAll([.. pages], CancellationToken.None);
                }
                catch (AggregateException)
                {
                }

                lock (OpenLock)
                {
                    pdf.Dispose();
                    _openDocs--;
                }
            }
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
            queue.CompleteAdding();
            loader?.Join();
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
