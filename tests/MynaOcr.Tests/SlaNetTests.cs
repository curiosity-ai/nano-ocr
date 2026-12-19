using System.Text.Json;
using MynaOcr.Imaging;
using MynaOcr.Onnx;
using MynaOcr.Tables;

namespace MynaOcr.Tests;

/// <summary>
/// SLANet_plus (<see cref="SlaNet"/>) against the Python prototype in
/// tools/slanet, run by tools/reference/dump_slanet.py into tests/fixtures/slanet: the model input byte for byte, the
/// model's outputs (this library's interpreter, the decoder an ONNX <c>Loop</c>) against onnxruntime, the decoded tokens
/// and cell boxes, the matcher, the HTML and the gate, and whole pages.
/// </summary>
public sealed class SlaNetTests
{
    internal static string ModelPath()
    {
        for (DirectoryInfo? d = new(AppContext.BaseDirectory); d is not null; d = d.Parent)
        {
            string p = Path.Combine(d.FullName, "src", "MynaOcr.Models", "SlaNet", SlaNet.FileName);
            if (File.Exists(p)) return p;
        }

        throw Xunit.Sdk.SkipException.ForSkip("slanet_plus.onnx not found");
    }

    internal static readonly Lazy<SlaNet> Model = new(() => new SlaNet(new ModelProvider(), ModelPath()));

    public static TheoryData<string> Crops()
    {
        var d = new TheoryData<string>();
        string? dir = TestData.Fixtures is null ? null : Path.Combine(TestData.Fixtures, "slanet", "crops");
        if (dir is not null && Directory.Exists(dir))
            foreach (string f in Directory.GetFiles(dir, "*.npz").Order(StringComparer.Ordinal)) d.Add(Path.GetFileNameWithoutExtension(f));
        else d.Add("none");
        return d;
    }

    /// <summary>Input, outputs and decode against onnxruntime on the prototype's crops (research tables; local only).</summary>
    [Theory]
    [MemberData(nameof(Crops))]
    public void ModelMatchesOnnxRuntime(string crop)
    {
        string f = TestData.RequireFixture(Path.Combine("slanet", "crops", crop + ".npz"));
        var want = Npz.Load(f);
        var tokens = JsonDocument.Parse(File.ReadAllText(Path.ChangeExtension(f, ".json"))).RootElement.GetProperty("tokens")
            .EnumerateArray().Select(e => e.GetString()!).ToList();
        Tensor g = want["gray"];
        var gray = new GrayImage(g.Shape[1], g.Shape[0], [.. g.ToLongArray().Select(v => (byte)v)]);
        Tensor x = SlaNet.Preprocess(gray);
        ReadOnlySpan<float> wx = want["x"].Floats;
        Assert.Equal(wx.Length, x.Length);
        for (int i = 0; i < wx.Length; i++) Assert.True(x.Floats[i] == wx[i], $"input differs at {i}: {x.Floats[i]} vs {wx[i]}");
        var (loc, probs) = Model.Value.Raw(x);
        Assert.Equal(want["loc"].Shape, loc.Shape);
        Assert.Equal(want["probs"].Shape, probs.Shape);
        float dl = MaxDiff(loc.Floats, want["loc"].Floats), dp = MaxDiff(probs.Floats, want["probs"].Floats);
        SlaNetStructure s = SlaNet.Decode(loc.Floats, probs.Floats, loc.Shape[1], probs.Shape[2], gray.Width, gray.Height);
        TestContext.Current.TestOutputHelper?.WriteLine($"{crop}: {gray.Width}x{gray.Height}, {loc.Shape[1]} steps, max |loc - ort| {dl:E2}, |probs - ort| {dp:E2}");
        Assert.True(dl < 1e-3 && dp < 1e-3, $"loc {dl}, probs {dp}");
        Assert.Equal(tokens, s.Tokens);
        ReadOnlySpan<float> wb = want["boxes"].Floats;
        Assert.Equal(want["boxes"].Shape[0], s.Boxes.Count);
        for (int k = 0; k < s.Boxes.Count; k++)
            for (int j = 0; j < 4; j++)
                Assert.True(System.Math.Abs(s.Boxes[k][j] - wb[k * 4 + j]) <= 1, $"cell {k}: {string.Join(",", s.Boxes[k])} vs {wb[k * 4 + j]}");
        x.Release();
        loc.Release();
        probs.Release();
    }

    internal static float MaxDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = System.Math.Max(m, System.Math.Abs(a[i] - b[i]));
        return m;
    }
}
