using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using NanoOcr.Core;
using NanoOcr.Imaging;
using NanoOcr.Sumo;

/// <summary>
/// <c>nano-ocr sumo images…</c>: SumoOCR tiny (<c>sumoocr</c>'s command line): each image's text
/// lines, as text or one JSON object per image. <c>--bench</c> times warm pages instead.
/// </summary>
internal static class Sumo
{
    private const string Usage = """
        usage: nano-ocr sumo [options] images...

          --format text|json   text: one line per text line; json: one object per image (default: text)
          --threads N          cores to use (default: all)
          --max-side PX        detector's long-side cap (default: 1280; dense small print goes to 2400)
          --models DIR         a folder with det.onnx, rec.onnx, rec.classes.json, config.json
                               (default: downloaded once from Hugging Face, docsumo/sumoOCR-tiny)
          --no-fusion          run the graphs as written
          --bench              time warm pages instead: best and median of --runs after --warmup
          --runs N             timed pages per image (default: 7)
          --warmup N           untimed pages first (default: 2)
          --profile            with --bench: stage times of the timed pages, then one page's operators
        """;

    public static int Run(string[] args)
    {
        var images = new List<string>();
        string format = "text";
        string? models = null;
        int threads = 0, runs = 7, warmup = 2;
        bool bench = false, fusion = true, profile = false, ocr0Names = false;
        var options = new SumoOcrOptions();
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{a} needs a value");
            switch (a)
            {
                case "-h" or "--help": Console.WriteLine(Usage); return 0;
                case "--format": format = Next(); break;
                case "--threads" or "--cores": threads = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--max-side": options = options with { MaxSide = int.Parse(Next(), CultureInfo.InvariantCulture) }; break;
                case "--models": models = Next(); break;
                case "--no-fusion": fusion = false; break;
                case "--bench": bench = true; break;
                case "--profile": profile = true; break;
                case "--profile-nodes": profile = true; ocr0Names = true; break;
                case "--runs": runs = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                case "--warmup": warmup = int.Parse(Next(), CultureInfo.InvariantCulture); break;
                default:
                    if (a.StartsWith('-'))
                    {
                        Console.Error.WriteLine($"unknown option {a}\n{Usage}");
                        return 2;
                    }

                    images.Add(a);
                    break;
            }
        }

        if (images.Count == 0)
        {
            Console.Error.WriteLine(Usage);
            return 2;
        }

        if (threads > 0)
        {
            Parallelism.Default = new ParallelOptions { MaxDegreeOfParallelism = threads };
        }

        SumoModels set = models is null ? SumoModels.Load() : SumoModels.FromFolder(models);
        var ocr = new SumoOcr(set, options, fusion) { OperatorNames = ocr0Names };
        foreach (string path in images)
        {
            BgrImage img = BgrImage.Read(path);
            if (bench)
            {
                IReadOnlyList<SumoLine> lines = ocr.Read(img);
                for (int w = 1; w < warmup; w++)
                {
                    ocr.Read(img);
                }

                var stages = new System.Collections.Concurrent.ConcurrentDictionary<string, double>();
                if (profile)
                {
                    ocr.StageTimer = (k, v) => stages.AddOrUpdate(k, v, (_, a) => a + v);
                }

                var ms = new List<double>();
                long alloc0 = GC.GetTotalAllocatedBytes(true);
                for (int r = 0; r < runs; r++)
                {
                    long t = Stopwatch.GetTimestamp();
                    ocr.Read(img);
                    ms.Add(Stopwatch.GetElapsedTime(t).TotalMilliseconds);
                }

                double alloc = (GC.GetTotalAllocatedBytes(true) - alloc0) / (double)runs / (1 << 20);
                ms.Sort();
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"{Path.GetFileName(path),-28} lines={lines.Count,4} best={ms[0],7:F1} ms median={ms[ms.Count / 2],7:F1} worst={ms[^1],7:F1} alloc={alloc,6:F1} MiB/page"));
                if (profile)
                {
                    foreach ((string k, double v) in stages.OrderBy(p => p.Key))
                    {
                        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    {k,-12} {v / runs,8:F1} ms/page"));
                    }

                    var ops = new System.Collections.Concurrent.ConcurrentDictionary<string, double>();
                    ocr.StageTimer = null;
                    ocr.OperatorTimer = (m, k, v) => ops.AddOrUpdate($"{m} {k}", v, (_, a) => a + v);
                    ocr.Read(img);
                    ocr.OperatorTimer = null;
                    foreach ((string k, double v) in ops.OrderByDescending(p => p.Value).Take(ocr0Names ? 40 : 16))
                    {
                        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"    op {k,-28} {v,8:F1} ms"));
                    }
                }

                continue;
            }

            IReadOnlyList<SumoLine> result = ocr.Read(img);
            if (format == "json")
            {
                using var stream = new MemoryStream();
                using (var json = new Utf8JsonWriter(stream, new JsonWriterOptions { Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
                {
                    json.WriteStartObject();
                    json.WriteString("image", path);
                    json.WriteStartArray("lines");
                    foreach (SumoLine l in result)
                    {
                        json.WriteStartObject();
                        json.WriteString("text", l.Text);
                        json.WriteNumber("conf", l.Confidence);
                        json.WriteStartArray("box");
                        foreach (PointF p in l.Box)
                        {
                            json.WriteStartArray();
                            json.WriteNumberValue((double)p.X);
                            json.WriteNumberValue((double)p.Y);
                            json.WriteEndArray();
                        }

                        json.WriteEndArray();
                        json.WriteEndObject();
                    }

                    json.WriteEndArray();
                    json.WriteEndObject();
                }

                Console.WriteLine(System.Text.Encoding.UTF8.GetString(stream.ToArray()));
            }
            else
            {
                if (images.Count > 1)
                {
                    Console.WriteLine($"==> {path} <==");
                }

                Console.WriteLine(string.Join("\n", result.Select(l => l.Text)));
            }
        }

        return 0;
    }
}
