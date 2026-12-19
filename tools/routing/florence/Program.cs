// Runs Florence2 the way Mosaik's OCRExtractor.Florence2 does: OCR_WITH_REGION, regions joined in order.
// usage: florence MODELDIR OUTDIR files...   (writes OUTDIR/<name>.txt, prints name<TAB>seconds)
using System.Diagnostics;
using Florence2;
using Microsoft.ML.OnnxRuntime;
using Microsoft.Extensions.Logging.Abstractions;

var modelDir = args[0]; var outDir = args[1]; Directory.CreateDirectory(outDir);
var src = new FlorenceModelDownloader(modelDir);
if (!src.IsReady) await src.DownloadModelsAsync(s => Console.Error.WriteLine($"{s.Progress:P0} {s.Error} {s.Message}"), NullLogger.Instance, CancellationToken.None);
var model = new Florence2Model(src, new SessionOptions { InterOpNumThreads = 1, IntraOpNumThreads = Environment.ProcessorCount });
// warm-up
using (var w = File.OpenRead(args[2])) model.Run(TaskTypes.OCR_WITH_REGION, [w], textInput: null, default);
foreach (var f in args.Skip(2))
{
    using var s = File.OpenRead(f);
    var sw = Stopwatch.StartNew();
    var res = model.Run(TaskTypes.OCR_WITH_REGION, [s], textInput: null, default);
    sw.Stop();
    var lines = res.SelectMany(r => r.OCRBBox ?? []).Select(b => b.Text);
    File.WriteAllText(Path.Combine(outDir, Path.GetFileNameWithoutExtension(f) + ".txt"), string.Join("\n", lines));
    Console.WriteLine($"{Path.GetFileNameWithoutExtension(f)}\t{sw.Elapsed.TotalSeconds:0.000}");
}
