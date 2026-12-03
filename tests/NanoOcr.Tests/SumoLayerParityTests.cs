using System.Text.Json;
using NanoOcr.Onnx;
using NanoOcr.Quantized;
using NanoOcr.Sumo;
using Xunit;

namespace NanoOcr.Tests;

/// <summary>
/// SumoOCR tiny's two INT8 QDQ models, every tensor compared with ONNX Runtime's after its QDQ
/// fusions (<c>tools/reference/dump_sumo.py --what layers</c>). Byte tensors are compared exactly;
/// float tensors within the float tolerance. Skipped when the dumps are absent.
/// </summary>
public class SumoLayerParityTests(ITestOutputHelper output)
{
    internal static string Dir => Path.Combine(TestData.Root, "tests", "data", "reference", "sumo");

    private static readonly Lazy<SumoModels?> LazyModels = new(() =>
    {
        try
        {
            return SumoModels.Load();
        }
        catch (Exception)
        {
            return null;
        }
    });

    /// <summary>The model set (downloaded once into the cache), or null when it cannot be had.</summary>
    internal static SumoModels? Models => LazyModels.Value;

    public static TheoryData<string> Names => new() { "det", "rec" };

    /// <summary>
    /// The detector run end to end: every byte equals ONNX Runtime's (its float side steps —
    /// squeeze-excite means and gates, the neck's sums, the head — land on the same bytes).
    /// </summary>
    [Fact]
    public void DetectorMatchesOnnxRuntimeEndToEnd() => Check("det", force: false, maxByteFraction: 0, maxByteDiff: 0);

    /// <summary>
    /// The recognizer layer by layer: each layer gets ONNX Runtime's inputs (its outputs are replaced
    /// by the reference after being compared). Run end to end, its float layers' rounding feeds
    /// requantizations that amplify it: ONNX Runtime itself, between ORT_ENABLE_EXTENDED and
    /// ORT_ENABLE_ALL, moves the final probabilities by up to 0.7 on these crops. Locally, a byte
    /// may differ by one where the float before it lands on a rounding tie.
    /// </summary>
    [Fact]
    public void RecognizerMatchesOnnxRuntimeLayerByLayer() => Check("rec", force: true, maxByteFraction: 1e-4, maxByteDiff: 1);

    /// <summary>The detector layer by layer too (forced inputs), for symmetry with the recognizer.</summary>
    [Fact]
    public void DetectorMatchesOnnxRuntimeLayerByLayer() => Check("det", force: true, maxByteFraction: 0, maxByteDiff: 0);

    private void Check(string model, bool force, double maxByteFraction, int maxByteDiff)
    {
        string npz = Path.Combine(Dir, "layers", model + ".npz");
        Assert.SkipUnless(File.Exists(npz), $"Reference dump {npz} missing; run tools/reference/dump_sumo.py.");
        Assert.SkipUnless(Models is not null, "The SumoOCR models could not be downloaded.");
        Dictionary<string, Tensor> arrays = Npz.Load(npz);
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "layers", model + ".json")));
        string[] values = meta.RootElement.GetProperty("values").EnumerateArray().Select(e => e.GetString()!).ToArray();
        int runs = meta.RootElement.GetProperty("runs").GetInt32();
        var session = new QdqSession(OnnxModel.Parse(model == "det" ? Models!.Detector : Models!.Recognizer), fuse: false);

        var failures = new List<string>();
        long byteTotal = 0, byteDiff = 0;
        int compared = 0;
        double worst = 0;
        string worstName = "";
        for (int run = 0; run < runs; run++)
        {
            var expected = new Dictionary<string, Tensor>(StringComparer.Ordinal);
            for (int i = 0; i < values.Length; i++)
            {
                expected[values[i]] = arrays[$"v.{run}.{i}"];
            }

            Tensor input = arrays[$"in.{run}"];
            var seen = new HashSet<string>(StringComparer.Ordinal);
            QValue result = session.Run(input.Floats.ToArray(), input.Shape, (name, actual) =>
            {
                if (!expected.TryGetValue(name, out Tensor? reference) || !seen.Add(name))
                {
                    return;
                }

                compared++;
                if (!reference.Shape.SequenceEqual(actual.Shape))
                {
                    failures.Add($"run {run} {name}: shape {string.Join('x', actual.Shape)} vs {string.Join('x', reference.Shape)}");
                    return;
                }

                if (reference.Type == ElementType.Int64)
                {
                    Assert.NotNull(actual.U8);
                    byte[] got = actual.ToLogicalBytes();
                    Span<long> want = reference.Longs;
                    int diff = 0, maxd = 0;
                    for (int i = 0; i < got.Length; i++)
                    {
                        int d = Math.Abs(got[i] - (int)want[i]);
                        if (d != 0)
                        {
                            diff++;
                            maxd = Math.Max(maxd, d);
                        }
                    }

                    byteTotal += got.Length;
                    byteDiff += diff;
                    if (force)
                    {
                        for (int i = 0; i < got.Length; i++)
                        {
                            actual.U8![actual.ChannelsLast ? actual.PhysicalIndex(i) : i] = (byte)want[i];
                        }
                    }

                    if ((maxd > maxByteDiff || diff > maxByteFraction * got.Length) && failures.Count < 20)
                    {
                        failures.Add($"run {run} {name}: {diff} of {got.Length} bytes differ (max {maxd})");
                    }
                }
                else
                {
                    float[] got = actual.ToLogicalFloats();
                    Span<float> want = reference.Floats;
                    double maxAbs = 0, maxRef = 1e-6;
                    for (int i = 0; i < got.Length; i++)
                    {
                        maxAbs = Math.Max(maxAbs, Math.Abs(got[i] - want[i]));
                        maxRef = Math.Max(maxRef, Math.Abs(want[i]));
                    }

                    double err = maxAbs / Math.Max(1, maxRef);
                    if (force)
                    {
                        for (int i = 0; i < got.Length; i++)
                        {
                            int at = actual.ChannelsLast ? actual.PhysicalIndex(i) : i;
                            if (actual.U8 is not null)
                            {
                                // A byte tensor ONNX Runtime keeps dequantized (MaxPool before a Concat).
                                actual.U8[at] = (byte)Math.Clamp(MathF.Round(want[i] / actual.Scale) + actual.Zero, 0, 255);
                            }
                            else
                            {
                                actual.F![at] = want[i];
                            }
                        }
                    }

                    if (err > worst)
                    {
                        worst = err;
                        worstName = name;
                    }

                    if (err > Tolerance && failures.Count < 20)
                    {
                        failures.Add($"run {run} {name}: float error {err:E2}");
                    }
                }
            });
            result.Release();
            Assert.True(seen.Count == values.Length, $"run {run}: only {seen.Count} of {values.Length} tensors were produced: missing {string.Join(", ", values.Except(seen).Take(8))}");
        }

        output.WriteLine($"{model}: {compared} tensors compared over {runs} runs; {byteDiff} of {byteTotal} bytes differ; worst float error {worst:E2} at {worstName}");
        foreach (string f in failures)
        {
            output.WriteLine(f);
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>Float tolerance (normalized by max(1, |reference|)): summation order differs from ONNX Runtime's.</summary>
    private const double Tolerance = 2e-4;

    /// <summary>Folding byte tables into the convolutions changes no byte of the result.</summary>
    [Theory]
    [MemberData(nameof(Names))]
    public void FusedEqualsUnfused(string model)
    {
        string npz = Path.Combine(Dir, "layers", model + ".npz");
        Assert.SkipUnless(File.Exists(npz), $"Reference dump {npz} missing; run tools/reference/dump_sumo.py.");
        Assert.SkipUnless(Models is not null, "The SumoOCR models could not be downloaded.");
        Tensor input = Npz.Load(npz)["in.0"];
        byte[] bytes = model == "det" ? Models!.Detector : Models!.Recognizer;
        QValue a = new QdqSession(OnnxModel.Parse(bytes), fuse: true).Run(input.Floats.ToArray(), input.Shape);
        QValue b = new QdqSession(OnnxModel.Parse(bytes), fuse: false).Run(input.Floats.ToArray(), input.Shape);
        Assert.Equal(b.ToLogicalFloats(), a.ToLogicalFloats());
    }
}
