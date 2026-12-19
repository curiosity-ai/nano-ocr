using System.Security.Cryptography;
using System.Text.Json;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// A record, not a check: <c>NANO_HASH_OUT=&lt;file&gt;</c> runs every recorded run of every model (the trace and the
/// <c>onnx_extra</c> runs, as <see cref="ModelParityTests"/> does with <c>NANO_PARITY_RUNS</c> unlimited) on
/// <c>NANO_HASH_THREADS</c> threads (default 1) and writes one line per output with the SHA-256 of its bytes. Two builds'
/// files are equal exactly when every output of every run is bit-identical — the check a performance change that must
/// not move arithmetic is held to (<c>diff</c> the files). Skipped otherwise.
/// </summary>
public class OutputHashTests
{
    [Fact]
    public void WriteHashes()
    {
        string outFile = Environment.GetEnvironmentVariable("NANO_HASH_OUT") ?? "";
        if (outFile.Length == 0) Assert.Skip("set NANO_HASH_OUT");
        string models = TestData.RequireModels();
        string trace = TestData.RequireFixture("trace");
        int threads = int.TryParse(Environment.GetEnvironmentVariable("NANO_HASH_THREADS"), out int t) ? t : 1;
        using var scope = Core.Parallelism.Use(threads);
        var lines = new List<string>();
        foreach (string modelPath in Directory.GetFiles(models, "*.onnx").Order())
        {
            string model = Path.GetFileName(modelPath);
            IEnumerable<string> Runs(string dir) => File.Exists(Path.Combine(dir, "index.json"))
                ? JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "index.json"))).RootElement.EnumerateArray()
                    .Where(e => e.GetProperty("model").GetString() == model)
                    .Select(e => Path.Combine(dir, e.GetProperty("file").GetString()!))
                : [];
            var runs = Directory.GetDirectories(trace).Order().SelectMany(Runs).ToList();
            if (TestData.Fixtures is { } fixtures) runs.AddRange(Runs(Path.Combine(fixtures, "onnx_extra")));
            if (runs.Count == 0) continue;
            var session = new InferenceSession(modelPath);
            foreach (string file in runs)
            {
                var feeds = Npz.Load(file).Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value);
                Tensor[] outs = session.Run(feeds);
                string run = $"{Path.GetFileName(Path.GetDirectoryName(file))}/{Path.GetFileName(file)}";
                for (int i = 0; i < outs.Length; i++)
                {
                    byte[] bytes = outs[i].Type switch
                    {
                        ElementType.Float => System.Runtime.InteropServices.MemoryMarshal.AsBytes(outs[i].Floats).ToArray(),
                        _ => System.Runtime.InteropServices.MemoryMarshal.AsBytes(outs[i].ToLongArray().AsSpan()).ToArray(),
                    };
                    lines.Add($"{model}\t{run}\t{session.OutputNames[i]}\t[{string.Join(",", outs[i].Shape)}]\t{Convert.ToHexString(SHA256.HashData(bytes))[..24]}");
                    outs[i].Release();
                }
            }
        }

        File.WriteAllLines(outFile, lines);
        TestContext.Current.TestOutputHelper?.WriteLine($"{lines.Count} outputs hashed into {outFile}");
    }
}
