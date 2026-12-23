using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// <see cref="NanoOcrOptions.Math"/> off against the Python pipeline run with the formula models absent from the model
/// folder (tests/fixtures/trace_nomath, written by tools/reference/trace_nomath.py): every page's HTML byte for byte and
/// its page JSON value for value, by replay (every feed checked) and through the interpreter.
/// </summary>
public sealed class MathSwitchTests
{
    public static TheoryData<string> Documents() => PipelineParityTests.Documents();
    public static TheoryData<string> ImageDocuments() => PipelineParityTests.ImageDocuments();

    private static NanoOcrOptions Off(ModelProvider provider, int threads) => new() { Math = false, Provider = provider, Threads = threads, Reference = true };

    [Theory]
    [MemberData(nameof(ImageDocuments))]
    public void Replay(string doc)
    {
        string models = TestData.RequireModels();
        var replay = new ReplayModels(doc, models, "trace_nomath");
        var conv = new Converter(models, Off(replay, 1));
        Assert.Null(conv.Math);
        Assert.Null(conv.MathV1);
        var diffs = PipelineParityTests.Compare(doc, conv, traceRoot: "trace_nomath");
        Assert.True(replay.Mismatches.Count == 0, "feeds differ from Python's:\n" + string.Join("\n", replay.Mismatches.Take(30)));
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(30)));
        replay.AssertAllConsumed();
    }

    [Theory]
    [MemberData(nameof(Documents))]
    public void Interpreter(string doc)
    {
        string models = TestData.RequireModels();
        TestData.RequireFixture(Path.Combine("trace_nomath", doc, "pages.json"));
        var diffs = PipelineParityTests.Compare(doc, new Converter(models, Off(new ModelProvider(), 0)), confTolerance: 1e-4, traceRoot: "trace_nomath");
        // as in PipelineParityTests.Interpreter: multipage_g4's one line confidence across the 4th-decimal boundary
        diffs.RemoveAll(d => d.StartsWith("note:", StringComparison.Ordinal));
        Assert.True(diffs.Count == 0, string.Join("\n", diffs.Take(30)));
    }
}
