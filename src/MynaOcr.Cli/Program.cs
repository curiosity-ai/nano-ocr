using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using MynaOcr.Imaging;

namespace MynaOcr.Cli;

/// <summary>
/// Port of <c>myna_ocr/cli.py</c> (<c>myna-ocr</c>): read PDFs and images; write HTML, JSON with boxes, overlay images
/// and a searchable PDF.
/// <code>
/// myna-ocr INPUT [INPUT ...] --models DIR [--out DIR] [--json] [--html] [--overlay] [--pdf] [--pages N] [--threads 4] [--dpi 300]
/// myna-ocr download [--models DIR]
/// </code>
/// With none of --json / --html / --overlay / --pdf given, all four are written: OUT/&lt;name&gt;.json,
/// OUT/&lt;name&gt;.html, OUT/&lt;name&gt;.p&lt;k&gt;.png, OUT/&lt;name&gt;.searchable.pdf. Inputs that share a file name
/// get a numeric suffix (&lt;name&gt;-2, ...). An input that cannot be read is reported and skipped; the exit code is then 1.
/// </summary>
internal static class Program
{
    private const string Usage =
        "usage: myna-ocr [-h] --models MODELS [--out OUT] [--json] [--html] [--overlay] [--pdf] [--pages PAGES] [--threads THREADS] [--dpi DPI] inputs [inputs ...]\n" +
        "       myna-ocr download [--models DIR]";

    private const string Help = Usage + @"

Convert PDFs and images to HTML, JSON with boxes, overlay images and searchable PDFs.

positional arguments:
  inputs             PDF or image files (the type is read from the file's bytes)

options:
  -h, --help         show this help message and exit
  --models MODELS    folder with the models (det.onnx, recognizer, ...)
  --out OUT          output folder (created if missing; default: the current folder)
  --json             write <name>.json: blocks, lines and words with boxes
  --html             write <name>.html: the reading-order HTML
  --overlay          write <name>.p<k>.png: each page with its blocks and lines drawn
  --pdf              write <name>.searchable.pdf: page images with invisible text
  --pages PAGES      first N pages only (0: all)
  --threads THREADS  CPU threads (default 4)
  --dpi DPI          resolution of image inputs that declare none, for the point sizes in JSON and the searchable PDF
                     (default 200; PDFs always use their real size)

download: fetch the released model folder (Hugging Face greasebird/myna-ocr) into --models (default: myna_models).";

    private sealed class Options
    {
        public List<string> Inputs { get; } = [];
        public string? Models;
        public string Out = ".";
        public bool Json, Html, Overlay, Pdf;
        public int Pages;
        public int Threads = 4;
        public double Dpi;
    }

    private static int Error(string msg)
    {
        Console.Error.WriteLine(Usage);
        Console.Error.WriteLine($"myna-ocr: error: {msg}");
        return 2;
    }

    private static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "download") return Download(args[1..]);
        if (args.Length > 0 && args[0] == "bench") return Bench(args[1..]);
        var a = new Options();
        for (int i = 0; i < args.Length; i++)
        {
            string s = args[i];
            string? Next() => i + 1 < args.Length ? args[++i] : null;
            switch (s)
            {
                case "-h" or "--help":
                    Console.WriteLine(Help);
                    return 0;
                case "--json": a.Json = true; break;
                case "--html": a.Html = true; break;
                case "--overlay": a.Overlay = true; break;
                case "--pdf": a.Pdf = true; break;
                case "--models": a.Models = Next() ?? (string?)null; if (a.Models is null) return Error("argument --models: expected one argument"); break;
                case "--out": a.Out = Next() ?? ""; if (a.Out.Length == 0) return Error("argument --out: expected one argument"); break;
                case "--pages":
                    if (!int.TryParse(Next(), NumberStyles.Integer, CultureInfo.InvariantCulture, out a.Pages)) return Error("argument --pages: invalid int value");
                    break;
                case "--threads":
                    if (!int.TryParse(Next(), NumberStyles.Integer, CultureInfo.InvariantCulture, out a.Threads)) return Error("argument --threads: invalid int value");
                    break;
                case "--dpi":
                    if (!double.TryParse(Next(), NumberStyles.Float, CultureInfo.InvariantCulture, out a.Dpi)) return Error("argument --dpi: invalid float value");
                    break;
                default:
                    if (s.StartsWith("--", StringComparison.Ordinal)) return Error($"unrecognized arguments: {s}");
                    a.Inputs.Add(s);
                    break;
            }
        }

        if (a.Models is null) return Error("the following arguments are required: --models");
        if (a.Inputs.Count == 0) return Error("the following arguments are required: inputs");
        if (a.Pages < 0 || a.Dpi < 0 || a.Threads < 1) return Error("--pages and --dpi must be >= 0 and --threads >= 1");
        if (!File.Exists(Path.Combine(a.Models, "det.onnx"))) return Error($"--models {a.Models}: not a model folder (no det.onnx)");
        if (!(a.Json || a.Html || a.Overlay || a.Pdf)) a.Json = a.Html = a.Overlay = a.Pdf = true;
        var conv = new Converter(a.Models, a.Threads);
        Directory.CreateDirectory(a.Out);
        int failed = 0;
        var used = new Dictionary<string, int>();
        foreach (string path in a.Inputs)
        {
            string stem = Path.GetFileNameWithoutExtension(path);
            used[stem] = used.GetValueOrDefault(stem) + 1;
            string name = used[stem] == 1 ? stem : $"{stem}-{used[stem]}";
            int n;
            try
            {
                long t0 = Stopwatch.GetTimestamp();
                n = ConvertOne(conv, path, a, name);
                Console.Error.WriteLine($"{path}: {n} pages -> {a.Out} ({Stopwatch.GetElapsedTime(t0).TotalSeconds:F1} s)");
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                failed++;
                string msg = string.IsNullOrEmpty(e.Message) ? e.GetType().Name : e.Message;
                Console.Error.WriteLine(msg.Contains(path, StringComparison.Ordinal) ? msg : $"{path}: {msg}");
            }
        }

        if (failed > 0) Console.Error.WriteLine($"{failed} of {a.Inputs.Count} inputs failed");
        return failed > 0 ? 1 : 0;
    }

    /// <summary><c>_convert_one</c>: convert one input and write its outputs as OUT/&lt;name&gt;.*; returns the number of pages.</summary>
    private static int ConvertOne(Converter conv, string path, Options a, string name)
    {
        List<Page> pages = [.. conv.Convert(path, a.Pages).Select(p => p.Page)];
        foreach (Page p in pages)   // an image that declares no resolution: --dpi
            if (p.Dpi == 0 && a.Dpi != 0) p.Dpi = a.Dpi;
        var utf8 = new UTF8Encoding(false);
        if (a.Json) File.WriteAllText(Path.Combine(a.Out, $"{name}.json"), Export.DocumentJson(path, pages), utf8);
        if (a.Html) File.WriteAllText(Path.Combine(a.Out, $"{name}.html"), Export.DocumentHtml(pages), utf8);
        if (a.Overlay || a.Pdf)
        {
            foreach (string old in Directory.EnumerateFiles(a.Out, $"{name}.p*.png"))   // overlays of an earlier run with more pages
            {
                string f = Path.GetFileName(old);
                string mid = f[(name.Length + 2)..^4];
                if (mid.Length > 0 && mid.All(char.IsAsciiDigit)) File.Delete(old);
            }

            SearchablePdf? w = a.Pdf ? new SearchablePdf() : null;
            int k = 0;
            foreach (GrayImage g in PageImages(path, PipelineOps.Dpi, a.Pages))
            {
                if (k >= pages.Count) break;
                Page p = pages[k];
                if (a.Overlay) File.WriteAllBytes(Path.Combine(a.Out, $"{name}.p{k + 1}.png"), Png.EncodeRgb(Export.Overlay(p, g)));
                w?.Add(g, p);
                k++;
            }

            w?.Save(Path.Combine(a.Out, $"{name}.searchable.pdf"));
        }

        return pages.Count;
    }

    /// <summary>
    /// <c>_page_images</c>: the pages as gray images, one at a time, the first n (0: all). PDF pages are rendered as the
    /// pipeline renders them (dpi, capped at MAX_PIXELS, annotations drawn); images are read as the pipeline reads them.
    /// </summary>
    private static IEnumerable<GrayImage> PageImages(string path, double dpi, int n)
    {
        if (PipelineOps.IsPdf(path))
        {
            using var pdf = Pdf.PdfDocument.Open(path);
            int count = n > 0 ? Math.Min(n, pdf.PageCount) : pdf.PageCount;
            for (int i = 0; i < count; i++)
            {
                GrayImage g;
                using (Pdf.PdfPage page = pdf.GetPage(i))
                {
                    double wPt = page.Width, hPt = page.Height;
                    double scale = Math.Min(dpi / 72.0, Math.Sqrt(PdfPage.MaxPixels / Math.Max(wPt * hPt, 1.0)));
                    g = page.Render(scale);
                }

                yield return g;
            }

            yield break;
        }

        List<GrayImage> frames = ImageReader.TiffFrames(path) ?? [ImageReader.ReadImage(path)];
        foreach (GrayImage g in n > 0 ? frames.Take(n) : frames) yield return g;
    }

    // ----------------------------------------------------------------- bench

    /// <summary>
    /// <c>myna-ocr bench FILES --models DIR [--threads N] [--runs R]</c>: one untimed pass over the files (JIT, pools),
    /// then R timed passes; per file the best wall time, and the stage timings (page.timings) summed over the last pass.
    /// </summary>
    private static int Bench(string[] args)
    {
        string? models = null;
        int threads = 1, runs = 3;
        var files = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--models": models = args[++i]; break;
                case "--threads": threads = int.Parse(args[++i], CultureInfo.InvariantCulture); break;
                case "--runs": runs = int.Parse(args[++i], CultureInfo.InvariantCulture); break;
                default: files.Add(args[i]); break;
            }
        }

        if (models is null || files.Count == 0) return Error("bench: FILES and --models are required");
        var conv = new Converter(models, threads);
        foreach (string f in files) foreach (var _ in conv.Convert(f)) { }
        var best = files.ToDictionary(f => f, _ => double.MaxValue);
        var stages = new SortedDictionary<string, double>(StringComparer.Ordinal);
        for (int r = 0; r < runs; r++)
        {
            foreach (string f in files)
            {
                long t0 = Stopwatch.GetTimestamp();
                List<Page> pages = [.. conv.Convert(f).Select(p => p.Page)];
                best[f] = Math.Min(best[f], Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
                if (r == runs - 1)
                    foreach (Page p in pages)
                        foreach (var (k, v) in p.Timings)
                            if (k.EndsWith("_ms", StringComparison.Ordinal)) stages[k] = stages.GetValueOrDefault(k) + v;
            }
        }

        foreach (string f in files) Console.WriteLine($"{Path.GetFileName(f)}\t{best[f]:F0}");
        Console.WriteLine($"TOTAL\t{best.Values.Sum():F0}");
        Console.WriteLine("stages(last run, ms): " + string.Join(", ", stages.Select(kv => $"{kv.Key}: {kv.Value:F0}")));
        return 0;
    }

    // ----------------------------------------------------------------- download

    private const string Repo = "greasebird/myna-ocr";

    /// <summary><c>myna-ocr download [--models DIR]</c>: every file of the released model folder on Hugging Face.</summary>
    private static int Download(string[] args)
    {
        string dir = "myna_models";
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--models" && i + 1 < args.Length) dir = args[++i];
            else if (args[i] is "-h" or "--help")
            {
                Console.WriteLine("usage: myna-ocr download [--models DIR]\n\nFetch the released model folder (Hugging Face " + Repo + ").");
                return 0;
            }
            else return Error($"unrecognized arguments: {args[i]}");
        }

        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
            http.DefaultRequestHeaders.UserAgent.ParseAdd("myna-ocr-dotnet");
            using JsonDocument api = JsonDocument.Parse(http.GetStringAsync($"https://huggingface.co/api/models/{Repo}").GetAwaiter().GetResult());
            List<string> files = [.. api.RootElement.GetProperty("siblings").EnumerateArray().Select(s => s.GetProperty("rfilename").GetString()!)
                .Where(f => !f.StartsWith('.') && !f.Contains("/."))];
            Directory.CreateDirectory(dir);
            foreach (string f in files)
            {
                string dst = Path.GetFullPath(Path.Combine(dir, f));
                if (!dst.StartsWith(Path.GetFullPath(dir), StringComparison.Ordinal)) continue;   // a file name that leaves the folder
                Directory.CreateDirectory(Path.GetDirectoryName(dst)!);
                string url = $"https://huggingface.co/{Repo}/resolve/main/{string.Join('/', f.Split('/').Select(Uri.EscapeDataString))}";
                using HttpResponseMessage r = http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead).GetAwaiter().GetResult();
                r.EnsureSuccessStatusCode();
                string tmp = dst + ".part";
                using (FileStream fs = File.Create(tmp)) r.Content.ReadAsStream().CopyTo(fs);
                File.Move(tmp, dst, overwrite: true);
                Console.Error.WriteLine($"{f}: {new FileInfo(dst).Length:N0} bytes");
            }

            Console.Error.WriteLine($"{files.Count} files -> {dir}");
            return 0;
        }
        catch (Exception e) when (e is HttpRequestException or IOException or JsonException or TaskCanceledException)
        {
            Console.Error.WriteLine($"download: {e.Message}");
            return 1;
        }
    }
}

/// <summary>A minimal PNG writer (8-bit RGB, filter 0, zlib) for the overlay images.</summary>
internal static class Png
{
    public static byte[] EncodeRgb(RgbImage img)
    {
        int w = img.Width, h = img.Height;
        var raw = new byte[h * (1 + 3 * w)];
        for (int y = 0; y < h; y++) img.Pixels.AsSpan(y * 3 * w, 3 * w).CopyTo(raw.AsSpan(y * (1 + 3 * w) + 1));
        using var ms = new MemoryStream();
        ms.Write([0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        var ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr, w);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4), h);
        ihdr[8] = 8;
        ihdr[9] = 2;
        Chunk(ms, "IHDR", ihdr);
        Chunk(ms, "IDAT", Zlib.Compress(raw, 6));
        Chunk(ms, "IEND", []);
        return ms.ToArray();
    }

    private static readonly uint[] Table = [.. Enumerable.Range(0, 256).Select(n =>
    {
        uint c = (uint)n;
        for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        return c;
    })];

    private static uint Crc(uint c, ReadOnlySpan<byte> data)
    {
        foreach (byte b in data) c = Table[(c ^ b) & 0xFF] ^ (c >> 8);
        return c;
    }

    private static void Chunk(Stream s, string type, ReadOnlySpan<byte> data)
    {
        Span<byte> b4 = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(b4, data.Length);
        s.Write(b4);
        byte[] t = Encoding.ASCII.GetBytes(type);
        s.Write(t);
        s.Write(data);
        uint crc = Crc(Crc(0xFFFFFFFFu, t), data) ^ 0xFFFFFFFFu;
        BinaryPrimitives.WriteUInt32BigEndian(b4, crc);
        s.Write(b4);
    }
}
