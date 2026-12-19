using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// A diagnostic, not a check: <c>NANO_DEBUG_MODEL=&lt;model.onnx&gt;</c>, <c>NANO_DEBUG_RUN=&lt;recorded run .npz&gt;</c> and
/// <c>NANO_DEBUG_VALUES=&lt;npz&gt;</c> (every node output of the same run from onnxruntime, written by
/// <c>tools/reference/dump_values.py</c>) runs the model unfused with an observer and prints, in graph order, each
/// value that differs from onnxruntime's — the way to find the first node where the two part. Skipped otherwise.
/// </summary>
public class ModelDebugTests
{
    [Fact]
    public void FirstDivergence()
    {
        string? model = Environment.GetEnvironmentVariable("NANO_DEBUG_MODEL");
        string? run = Environment.GetEnvironmentVariable("NANO_DEBUG_RUN");
        string? values = Environment.GetEnvironmentVariable("NANO_DEBUG_VALUES");
        if (model is null || run is null || values is null) Assert.Skip("set NANO_DEBUG_MODEL, NANO_DEBUG_RUN and NANO_DEBUG_VALUES");
        var want = Npz.Load(values).ToDictionary(kv => kv.Key.Replace('|', '/'), kv => kv.Value);
        var rec = Npz.Load(run);
        var feeds = rec.Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value);
        var session = new InferenceSession(model);
        Tensor.PoisonForTests = Environment.GetEnvironmentVariable("NANO_DEBUG_POISON") == "1";
        // NANO_DEBUG_WARMUP: runs (';'-separated .npz) to execute first, to expose state carried from one run to the next.
        foreach (string w in (Environment.GetEnvironmentVariable("NANO_DEBUG_WARMUP") ?? "").Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            var r = Npz.Load(w);
            foreach (Tensor t in session.Run(r.Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value)))
            {
                t.Release();
            }
        }

        var lines = new List<string>();
        int compared = 0;
        Tensor[] final = session.Run(feeds, (name, t) =>
        {
            if (!want.TryGetValue(name, out Tensor? w)) return;
            compared++;
            string? diff = ModelParityTests.Diff(w, t);
            if (diff is null && w.Type == ElementType.Float && t.Type == ElementType.Float && w.Shape.SequenceEqual(t.Shape))
            {
                double e = ModelParityTests.WorstError(w.Floats, t.Floats);
                if (e > (double.TryParse(Environment.GetEnvironmentVariable("NANO_DEBUG_REPORT_ABOVE"), out double above) ? above : 1e-5)) diff = $"worst {e:E2}";
            }

            if (diff is not null) lines.Add($"{name}: {diff}");
        });
        // The outputs as returned, after the run (an output whose storage was freed early would differ here only).
        for (int i = 0; i < final.Length; i++)
        {
            if (want.TryGetValue(session.OutputNames[i], out Tensor? w) && ModelParityTests.Diff(w, final[i]) is { } d)
            {
                lines.Add($"returned {session.OutputNames[i]}: {d}");
            }
        }

        string report = $"{compared} values compared\n" + string.Join("\n", lines.Take(400));
        File.WriteAllText(Environment.GetEnvironmentVariable("NANO_DEBUG_OUT") ?? Path.Combine(Path.GetTempPath(), "myna_debug.txt"), report);
        Assert.True(lines.Count == 0, report);
    }
}
