using System.Diagnostics;
using MynaOcr.Onnx;

namespace MynaOcr.Tests;

/// <summary>
/// A measurement, not a check: <c>MYNA_OPBENCH=1</c> times single convolutions at the shapes the small CNNs run
/// (warm, one thread, best and median of 200 calls). Skipped otherwise.
/// </summary>
public class OpBenchTests
{
    [Fact]
    public void Convolutions()
    {
        if (Environment.GetEnvironmentVariable("MYNA_OPBENCH") != "1") Assert.Skip("set MYNA_OPBENCH=1");
        using var scope = Core.Parallelism.Use(1);
        var lines = new List<string>();
        // (n, c, h, w, m, k, stride, group, act)
        foreach (var (n, c, h, w, m, k, s, g, act) in new[]
        {
            (32, 48, 8, 80, 48, 3, 1, 48, "Relu"),
            (32, 24, 16, 160, 24, 3, 2, 24, "Relu"),
            (32, 1, 32, 320, 24, 3, 2, 1, "Relu"),
            (32, 48, 8, 80, 48, 1, 1, 1, "Relu"),
            (16, 32, 8, 96, 32, 3, 1, 32, "Relu"),
        })
        {
            var node = new OnnxNode { OpType = "Conv", Name = "c" };
            node.Attributes["group"] = new OnnxAttribute { Name = "group", I = g };
            var st = new OnnxAttribute { Name = "strides" };
            st.Ints.AddRange([s, s]);
            node.Attributes["strides"] = st;
            var pd = new OnnxAttribute { Name = "pads" };
            int pad = k / 2;
            pd.Ints.AddRange([pad, pad, pad, pad]);
            node.Attributes["pads"] = pd;
            node.Attributes[Operators.FusedActivation] = new OnnxAttribute { Name = Operators.FusedActivation, S = act };
            var rnd = new Random(1);
            Tensor x = Tensor.Float([n, c, h, w]), wt = Tensor.Float([m, c / g, k, k]), b = Tensor.Float([m]);
            foreach (Tensor t in new[] { x, wt, b })
            {
                Span<float> f = t.Floats;
                for (int i = 0; i < f.Length; i++) f[i] = (float)(rnd.NextDouble() - 0.5);
            }

            var args = new List<Tensor?> { x, wt, b };
            var times = new List<double>();
            for (int r = 0; r < 220; r++)
            {
                long t0 = Stopwatch.GetTimestamp();
                Tensor o = Operators.Conv(node, args);
                if (r >= 20) times.Add(Stopwatch.GetElapsedTime(t0).TotalMicroseconds);
                o.Release();
            }

            times.Sort();
            lines.Add($"{n}x{c}x{h}x{w} -> {m} k{k} s{s} g{g}: best {times[0]:F0} us, median {times[times.Count / 2]:F0} us");
        }

        File.WriteAllLines(Environment.GetEnvironmentVariable("MYNA_BENCH_OUT") ?? Path.Combine(Path.GetTempPath(), "myna_opbench.txt"), lines);
    }
}
