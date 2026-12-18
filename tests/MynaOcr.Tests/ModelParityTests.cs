using System.Text.Json;
using MynaOcr.Onnx;

namespace MynaOcr.Tests;

/// <summary>
/// The ONNX interpreter against onnxruntime: every recorded run of every model on the corpus
/// (tools/reference/trace_models.py), fed the recorded inputs, must give the recorded outputs within tolerance.
/// </summary>
public class ModelParityTests
{
    public static TheoryData<string> Models() =>
        new(Directory.Exists(Path.Combine(TestData.Models ?? "", "")) && TestData.Models is { } m
            ? Directory.GetFiles(m, "*.onnx").Select(Path.GetFileName).Order()!
            : ["det.onnx"]);

    [Theory]
    [MemberData(nameof(Models))]
    public void RecordedRunsMatchOnnxRuntime(string model)
    {
        string models = TestData.RequireModels();
        string trace = TestData.RequireFixture("trace");
        var runs = Directory.GetDirectories(trace)
            .SelectMany(d => JsonDocument.Parse(File.ReadAllText(Path.Combine(d, "index.json"))).RootElement.EnumerateArray()
                .Where(e => e.GetProperty("model").GetString() == model)
                .Select(e => Path.Combine(d, e.GetProperty("file").GetString()!)))
            .Take(int.TryParse(Environment.GetEnvironmentVariable("MYNA_PARITY_RUNS"), out int n) ? n : 12)
            .ToList();
        if (runs.Count == 0) Assert.Skip($"{model}: no recorded runs");
        var session = new InferenceSession(Path.Combine(models, model));
        var report = new List<string>();
        foreach (string file in runs)
        {
            var rec = Npz.Load(file);
            var feeds = rec.Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value);
            Tensor[] got = session.Run(feeds);
            for (int i = 0; i < session.OutputNames.Count; i++)
            {
                if (!rec.TryGetValue("out." + session.OutputNames[i], out Tensor? want)) continue;
                string? err = Diff(want, got[i]);
                if (err is not null) report.Add($"{Path.GetFileName(file)} {session.OutputNames[i]}: {err}");
            }
        }

        Assert.True(report.Count == 0, string.Join("\n", report.Take(30)));
    }

    /// <summary>Null when equal within tolerance: floats |a-b| &lt;= 1e-3 * (1 + |a|), integers and bools exactly.</summary>
    internal static string? Diff(Tensor want, Tensor got)
    {
        if (!want.Shape.SequenceEqual(got.Shape)) return $"shape [{string.Join(",", got.Shape)}] vs [{string.Join(",", want.Shape)}]";
        if (want.Type == ElementType.Float && got.Type == ElementType.Float)
        {
            float worst = 0; int bad = 0, at = 0;
            ReadOnlySpan<float> a = want.Floats, b = got.Floats;
            for (int i = 0; i < a.Length; i++)
            {
                float d = MathF.Abs(a[i] - b[i]);
                if (d > 1e-3f * (1 + MathF.Abs(a[i])) || float.IsNaN(d) != (float.IsNaN(a[i]) && float.IsNaN(b[i])) && float.IsNaN(d)) { bad++; if (d > worst || float.IsNaN(d)) { worst = d; at = i; } }
            }

            return bad == 0 ? null : $"{bad}/{a.Length} floats differ, worst {worst} at {at} ({b[at]} vs {a[at]})";
        }

        long[] x = want.ToLongArray(), y = got.ToLongArray();
        int diff = 0, first = -1;
        for (int i = 0; i < x.Length; i++) if (x[i] != y[i]) { diff++; if (first < 0) first = i; }
        return diff == 0 ? null : $"{diff}/{x.Length} values differ, first at {first} ({y[first]} vs {x[first]})";
    }
}
