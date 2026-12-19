using System.Text.Json;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// The fusion pass must not change arithmetic: for every model, on its first recorded run (and the gathered-branch run
/// of the graph models), the fused graph's outputs equal the graph run as written, bit for bit.
/// </summary>
public class FusionTests
{
    [Theory]
    [MemberData(nameof(ModelParityTests.Models), MemberType = typeof(ModelParityTests))]
    public void FusedGraphEqualsUnfused(string model)
    {
        string models = TestData.RequireModels();
        string trace = TestData.RequireFixture("trace");
        IEnumerable<string> Runs(string dir) => File.Exists(Path.Combine(dir, "index.json"))
            ? JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "index.json"))).RootElement.EnumerateArray()
                .Where(e => e.GetProperty("model").GetString() == model)
                .Select(e => Path.Combine(dir, e.GetProperty("file").GetString()!))
            : [];
        var runs = Directory.GetDirectories(trace).Order().SelectMany(Runs).Take(1).ToList();
        if (TestData.Fixtures is { } fixtures) runs.AddRange(Runs(Path.Combine(fixtures, "onnx_extra")).TakeLast(1));
        if (runs.Count == 0) Assert.Skip($"{model}: no recorded runs");
        var session = new InferenceSession(Path.Combine(models, model));
        foreach (string file in runs)
        {
            var feeds = Npz.Load(file).Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value);
            Tensor[] fused = session.Run(feeds), plain = session.RunUnfused(feeds);
            for (int i = 0; i < fused.Length; i++)
            {
                Assert.Equal(plain[i].Shape, fused[i].Shape);
                Assert.True(plain[i].ToLongArray().SequenceEqual(fused[i].ToLongArray()) && (plain[i].Type != ElementType.Float
                    || plain[i].Floats.SequenceEqual(fused[i].Floats)), $"{Path.GetFileName(file)} {session.OutputNames[i]} differs");
            }
        }
    }
}
