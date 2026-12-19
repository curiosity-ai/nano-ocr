using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// Single-operator models against onnxruntime (tools/reference/dump_onnx_ops.py): the corner cases of the operators
/// added for the Myna OCR models that the recorded runs do not reach. Floats within 1e-5 relative, integers and bools
/// exactly, and the logistic bit for bit (it reproduces ORT's MLAS kernel).
/// </summary>
public class OperatorParityTests
{
    public static TheoryData<string> Cases() =>
        new(TestData.Fixtures is { } f && Directory.Exists(Path.Combine(f, "onnx_ops"))
            ? Directory.GetFiles(Path.Combine(f, "onnx_ops"), "*.onnx").Select(Path.GetFileNameWithoutExtension).Order()!
            : ["pad_constant"]);

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesOnnxRuntime(string name)
    {
        string dir = TestData.RequireFixture("onnx_ops");
        var session = new InferenceSession(Path.Combine(dir, name + ".onnx"));
        var rec = Npz.Load(Path.Combine(dir, name + ".npz"));
        Tensor[] got = session.Run(rec.Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value));
        for (int i = 0; i < got.Length; i++)
        {
            string output = session.OutputNames[i];
            Tensor want = rec["out." + output];
            Assert.Equal(want.Shape, got[i].Shape);
            if (want.Type == ElementType.Float)
            {
                ReadOnlySpan<float> a = want.Floats, b = got[i].Floats;
                bool exact = name == "log_sigmoid" && output == "s";
                for (int k = 0; k < a.Length; k++)
                {
                    Assert.True(a[k].Equals(b[k]) || !exact && MathF.Abs(a[k] - b[k]) <= 1e-5f * (1 + MathF.Abs(a[k])),
                        $"{output}[{k}]: {b[k]:R} vs onnxruntime {a[k]:R}");
                }
            }
            else
            {
                Assert.Equal(want.ToLongArray(), got[i].ToLongArray());
            }
        }
    }
}
