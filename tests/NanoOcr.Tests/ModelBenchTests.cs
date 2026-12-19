using System.Diagnostics;
using System.Text.Json;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// A measurement, not a check: <c>NANO_BENCH=1</c> times the interpreter on the runs
/// <c>tools/reference/bench_models.py</c> chose (tests/fixtures/bench/runs.json), warm, best and median of
/// <c>NANO_BENCH_RUNS</c> (default 7), on <c>NANO_BENCH_THREADS</c> threads (default 1), and prints them beside
/// onnxruntime's figures from the same script (<c>ort_t&lt;threads&gt;.json</c>). With <c>NANO_BENCH_PROFILE=1</c> it adds
/// each model's slowest operators. With <c>NANO_BENCH_CLOCK=thread</c> (one thread only) the figures are the calling
/// thread's CPU time instead of wall time: on a shared host that excludes the time the thread was descheduled, which
/// is most of the noise between runs. Skipped otherwise.
/// </summary>
public class ModelBenchTests
{
    [Fact]
    public void Bench()
    {
        if (Environment.GetEnvironmentVariable("NANO_BENCH") != "1") Assert.Skip("set NANO_BENCH=1");
        string models = TestData.RequireModels();
        string dir = TestData.RequireFixture("bench");
        int n = int.TryParse(Environment.GetEnvironmentVariable("NANO_BENCH_RUNS"), out int r) ? r : 7;
        int threads = int.TryParse(Environment.GetEnvironmentVariable("NANO_BENCH_THREADS"), out int t) ? t : 1;
        string? only = Environment.GetEnvironmentVariable("NANO_BENCH_ONLY");
        bool profile = Environment.GetEnvironmentVariable("NANO_BENCH_PROFILE") == "1";
        var runs = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "runs.json"))).RootElement;
        string ortFile = Path.Combine(dir, $"ort_t{threads}.json");
        JsonElement? ort = File.Exists(ortFile) ? JsonDocument.Parse(File.ReadAllText(ortFile)).RootElement : null;
        var lines = new List<string> { $"{"run",-32} {"C# best",9} {"median",9} {"ORT best",9} {"median",9} {"C#/ORT",7}" };
        var sessions = new Dictionary<string, InferenceSession>();
        using var scope = Core.Parallelism.Use(threads);
        foreach (JsonProperty entry in runs.EnumerateObject())
        {
            if (only is not null && !entry.Name.Contains(only, StringComparison.Ordinal)) continue;
            string model = entry.Value[0].GetString()!, file = entry.Value[1].GetString()!;
            if (!sessions.TryGetValue(model, out InferenceSession? session))
            {
                sessions[model] = session = new InferenceSession(Path.Combine(models, model));
            }

            var rec = Npz.Load(file);
            var feeds = rec.Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value);
            for (int w = 0; w < 3; w++) Release(session.Run(feeds));
            var times = new List<double>();
            bool threadClock = Environment.GetEnvironmentVariable("NANO_BENCH_CLOCK") == "thread" && threads == 1;
            for (int i = 0; i < n; i++)
            {
                long start = Stopwatch.GetTimestamp();
                double cpu0 = threadClock ? ThreadCpuMs() : 0;
                Tensor[] outs = session.Run(feeds);
                times.Add(threadClock ? ThreadCpuMs() - cpu0 : Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                Release(outs);
            }

            times.Sort();
            double best = times[0], median = times[times.Count / 2];
            double ob = double.NaN, om = double.NaN;
            if (ort is { } o && o.TryGetProperty(entry.Name, out JsonElement oe))
            {
                ob = oe.GetProperty("best").GetDouble();
                om = oe.GetProperty("median").GetDouble();
            }

            lines.Add($"{entry.Name,-32} {best,9:F2} {median,9:F2} {ob,9:F2} {om,9:F2} {best / ob,7:F2}");
            if (profile)
            {
                session.Profile = new Dictionary<string, double>();
                for (int i = 0; i < n; i++) Release(session.Run(feeds));
                foreach (var (k, v) in session.Profile.Where(kv => !kv.Key.StartsWith('#')).OrderByDescending(kv => kv.Value).Take(int.TryParse(Environment.GetEnvironmentVariable("NANO_BENCH_TOP"), out int top) ? top : 8))
                {
                    lines.Add($"    {v / n,8:F3} ms  x{session.Profile["#" + k] / n,4:F0}  {k}");
                }

                session.Profile = null;
            }
        }

        string report = string.Join("\n", lines);
        File.WriteAllText(Environment.GetEnvironmentVariable("NANO_BENCH_OUT") ?? Path.Combine(Path.GetTempPath(), "myna_bench.txt"), report);
        TestContext.Current.TestOutputHelper?.WriteLine(report);
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct Timespec
    {
        public long Sec;
        public long Nsec;
    }

    [System.Runtime.InteropServices.DllImport("libc", EntryPoint = "clock_gettime")]
    private static extern int ClockGetTime(int clock, out Timespec ts);

    /// <summary>CPU time of the calling thread (CLOCK_THREAD_CPUTIME_ID), in milliseconds.</summary>
    private static double ThreadCpuMs()
    {
        ClockGetTime(3, out Timespec ts);
        return (ts.Sec * 1e3) + (ts.Nsec / 1e6);
    }

    private static void Release(Tensor[] tensors)
    {
        foreach (Tensor t in tensors) t.Release();
    }
}
