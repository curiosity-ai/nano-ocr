using System.Collections.Concurrent;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// Parity over an extra corpus that is not committed (licences that forbid it, size): every document traced under
/// NANO_FIXTURES/trace by tools/reference/trace_models.py and found in NANO_DOCUMENTS, converted by replay (feeds
/// checked; NANO_EXTRA_MODE=replay, the default) or by the interpreter (NANO_EXTRA_MODE=interp) and compared with
/// Python's pages.json. Runs only when NANO_EXTRA_CORPUS names a report file; it never fails, it writes one line per
/// document (OK / FEEDS / JSON / HTML / ERROR) and the first differences below. NANO_EXTRA_ONLY filters documents by a
/// substring, NANO_EXTRA_PAR sets how many run at once (2). Default options except
/// <see cref="NanoOcrOptions.SidewaysFallback"/>, an extension that changes pages by design.
/// </summary>
public sealed class ExtraCorpusTests
{
    [Fact]
    public void Report()
    {
        string? report = Environment.GetEnvironmentVariable("NANO_EXTRA_CORPUS");
        if (string.IsNullOrEmpty(report)) throw Xunit.Sdk.SkipException.ForSkip("NANO_EXTRA_CORPUS not set");
        string mode = Environment.GetEnvironmentVariable("NANO_EXTRA_MODE") ?? "replay";
        string only = Environment.GetEnvironmentVariable("NANO_EXTRA_ONLY") ?? "";
        string models = TestData.RequireModels();
        string traces = TestData.RequireFixture("trace");
        var docs = Directory.EnumerateDirectories(traces).Select(Path.GetFileName).OfType<string>()
            .Where(d => only.Length == 0 || d.Contains(only, StringComparison.Ordinal)).Order(StringComparer.Ordinal).ToList();
        var lines = new ConcurrentDictionary<string, string>();
        var details = new ConcurrentDictionary<string, string>();
        int par = int.TryParse(Environment.GetEnvironmentVariable("NANO_EXTRA_PAR"), out int p) ? p : 2;
        Parallel.ForEach(docs, new ParallelOptions { MaxDegreeOfParallelism = par }, doc =>
        {
            ReplayModels? replay = mode == "replay" ? new ReplayModels(doc, models) : null;
            var opts = new NanoOcrOptions { Threads = 1, Provider = replay ?? new ModelProvider(), SidewaysFallback = false, Reference = true };
            List<string> diffs;
            string err = "";
            try
            {
                diffs = PipelineParityTests.Compare(doc, new Converter(models, opts), confTolerance: replay is null ? 1e-4 : 0);
            }
            catch (Exception e)
            {
                diffs = [];
                err = e.GetType().Name + ": " + e.Message;
            }

            var real = diffs.Where(d => !d.StartsWith("note:", StringComparison.Ordinal)).ToList();
            bool html = real.Any(d => d.Contains(" html differs", StringComparison.Ordinal));
            var feeds = replay?.Mismatches ?? [];
            string status = err.Length > 0 ? "ERROR" : real.Count == 0 && feeds.Count == 0 ? "OK" : html ? "HTML" : real.Count > 0 ? "JSON" : "FEEDS";
            lines[doc] = $"{status}\t{real.Count} diffs\t{feeds.Count} feed mismatches\t{doc}";
            if (status != "OK")
                details[doc] = $"== {doc}\n{err}\n" + string.Join("\n", feeds.Take(15)) + "\n" + string.Join("\n", real.Take(15)) + "\n";
        });
        File.WriteAllText(report, string.Join("\n", docs.Select(d => lines[d])) + "\n\n" + string.Join("\n", docs.Where(details.ContainsKey).Select(d => details[d])));
    }
}

public sealed class ExtraCorpusIsolate
{
    /// <summary>
    /// Which model's interpreter noise makes a page differ: for each document in NANO_EXTRA_DOCS ('|'-separated) and each
    /// model it runs, replay every model but that one, which runs with the interpreter (<see cref="ReplayModels.Interpret"/>),
    /// and write whether the page still equals Python's to the file NANO_EXTRA_ISOLATE. With NANO_EXTRA_INVERT=1 the
    /// opposite: every model interpreted but that one, so "same" names a model whose noise is necessary.
    /// </summary>
    [Fact]
    public void Isolate()
    {
        string? report = Environment.GetEnvironmentVariable("NANO_EXTRA_ISOLATE");
        if (string.IsNullOrEmpty(report)) throw Xunit.Sdk.SkipException.ForSkip("NANO_EXTRA_ISOLATE not set");
        string models = TestData.RequireModels();
        string traces = TestData.RequireFixture("trace");
        var docs = Environment.GetEnvironmentVariable("NANO_EXTRA_DOCS")!.Split('|', StringSplitOptions.RemoveEmptyEntries);
        var outp = new ConcurrentBag<string>();
        var jobs = docs.SelectMany(doc =>
        {
            using var ix = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(traces, doc, "index.json")));
            var all = ix.RootElement.EnumerateArray().Select(e => e.GetProperty("model").GetString()!).Distinct().ToList();
            return all.Select(m => (doc, m, all)).ToList();
        }).ToList();
        Parallel.ForEach(jobs, new ParallelOptions { MaxDegreeOfParallelism = 3 }, job =>
        {
            var replay = new ReplayModels(job.doc, models);
            if (Environment.GetEnvironmentVariable("NANO_EXTRA_INVERT") == "1")
                replay.Interpret.UnionWith(job.all.Where(x => x != job.m));
            else
                replay.Interpret.Add(job.m);
            var opts = new NanoOcrOptions { Threads = 1, Provider = replay, SidewaysFallback = false, Reference = true };
            string res;
            try
            {
                var diffs = PipelineParityTests.Compare(job.doc, new Converter(models, opts), confTolerance: 1e-4)
                    .Where(d => !d.StartsWith("note:", StringComparison.Ordinal)).ToList();
                res = diffs.Count == 0 ? "same" : $"{diffs.Count} diffs: {diffs[0].Split('\n')[0]}";
            }
            catch (Exception e)
            {
                res = "diverged: " + e.Message;
            }

            outp.Add($"{job.doc}\t{job.m}\t{res}");
        });
        File.WriteAllLines(report, outp.Order(StringComparer.Ordinal));
    }
}
