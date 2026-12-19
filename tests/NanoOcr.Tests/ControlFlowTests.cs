using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// ONNX <c>Loop</c> (<c>ControlFlow.BindLoop</c>) against onnxruntime on small graphs (tools/reference/dump_onnx_loop.py,
/// tests/fixtures/onnx_loop): a trip count with an outer-scope read and zero iterations; a condition-driven loop whose
/// carried value changes rank after the first step, with nested <c>If</c>s, and one whose condition is false on entry.
/// SLANet_plus's decoder (<see cref="SlaNetTests"/>) is the shipped model that uses it.
/// </summary>
public sealed class ControlFlowTests
{
    [Theory]
    [InlineData("trip", 0)]
    [InlineData("trip", 1)]
    [InlineData("cond", 0)]
    [InlineData("cond", 1)]
    public void LoopMatchesOnnxRuntime(string model, int k)
    {
        string dir = TestData.RequireFixture("onnx_loop");
        var session = new InferenceSession(Path.Combine(dir, model + ".onnx"));
        var npz = Npz.Load(Path.Combine(dir, $"{model}_{k}.npz"));
        var feeds = npz.Where(p => p.Key.StartsWith("in.", StringComparison.Ordinal)).ToDictionary(p => p.Key[3..], p => p.Value);
        foreach (bool fused in new[] { true, false })
        {
            Tensor[] outs = fused ? session.Run(feeds) : session.RunUnfused(feeds);
            for (int o = 0; o < outs.Length; o++)
            {
                Tensor want = npz["out." + session.OutputNames[o]];
                Assert.Equal(want.Shape, outs[o].Shape);
                Assert.Equal(want.ToFloatArray(), outs[o].ToFloatArray());
                outs[o].Release();
            }
        }
    }
}
