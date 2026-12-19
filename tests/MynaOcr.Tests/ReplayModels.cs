using System.Text.Json;
using MynaOcr.Onnx;

namespace MynaOcr.Tests;

/// <summary>
/// A <see cref="ModelProvider"/> that serves onnxruntime's recorded runs for one document (tools/reference/
/// trace_models.py) instead of running the models. Each model's runs are served in the order Python made them, and
/// every feed is first compared with what Python fed onnxruntime: integer and bool inputs exactly, float inputs within
/// <see cref="FloatTolerance"/> (absolute, after which a value counts as a mismatch). So a stage tested through this
/// provider is checked twice: its pre-processing by the feeds, its post-processing by what it makes of the outputs.
/// <para>Use <see cref="Mismatches"/> (or <see cref="AssertAllConsumed"/>) at the end of a test.</para>
/// </summary>
internal sealed class ReplayModels : ModelProvider
{
    private readonly string _dir;
    private readonly Dictionary<string, Queue<string>> _runs = [];
    private readonly Dictionary<string, List<string>> _inputs = [];
    private readonly string _modelDir;

    /// <param name="document">The document's name under tests/fixtures/trace (e.g. "page_two_column").</param>
    /// <param name="modelDir">The folder paths are resolved against (any; file existence is answered from the trace
    /// plus the real model folder when present).</param>
    /// <param name="traceRoot">The recordings' folder under tests/fixtures ("trace"; "trace_nomath" for the Python run
    /// without the formula models, tools/reference/trace_nomath.py).</param>
    public ReplayModels(string document, string? modelDir = null, string traceRoot = "trace")
    {
        _dir = TestData.RequireFixture(Path.Combine(traceRoot, document));
        _modelDir = modelDir ?? TestData.Models ?? "models";
        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(_dir, "index.json")));
        foreach (JsonElement e in doc.RootElement.EnumerateArray())
        {
            string model = e.GetProperty("model").GetString()!;
            if (!_runs.TryGetValue(model, out var q)) _runs[model] = q = new();
            q.Enqueue(e.GetProperty("file").GetString()!);
            if (!_inputs.ContainsKey(model) && e.TryGetProperty("inputs", out JsonElement ins))
                _inputs[model] = [.. ins.EnumerateObject().Select(p => p.Name[3..])];
        }
    }

    /// <summary>Largest absolute difference a float feed may have from Python's and still count as equal.</summary>
    public float FloatTolerance { get; set; } = 1e-4f;

    /// <summary>Every feed that differed from the recording, as "model#run input: detail".</summary>
    public List<string> Mismatches { get; } = [];

    /// <summary>
    /// Models (file names, e.g. "refine.onnx") that are run with the interpreter on the feeds the C# stage builds instead
    /// of served from the recording (their recorded runs are still consumed and their feeds still checked): replaying
    /// every model but one isolates what that model's interpreter noise does to the output.
    /// </summary>
    public HashSet<string> Interpret { get; } = [];

    private readonly Dictionary<string, InferenceSession> _sessions = [];

    /// <summary>Largest absolute float-feed difference seen, per model.</summary>
    public Dictionary<string, float> MaxFeedError { get; } = [];

    /// <summary>The model folder replayed against (pass it to the stage under test).</summary>
    public string ModelDir => _modelDir;

    public override bool Exists(string path) =>
        _runs.ContainsKey(Path.GetFileName(path)) || File.Exists(path);

    // A multi-task model is recorded under its own file name (wordgraph_mt.onnx) with the task input in the feeds.
    protected override IModelSession OpenFile(string path) => new Replay(this, Path.GetFileName(path));

    /// <summary>Fails the test if a feed differed or a recorded run was never asked for.</summary>
    public void AssertAllConsumed()
    {
        Assert.True(Mismatches.Count == 0, "feeds differ from Python's:\n" + string.Join("\n", Mismatches.Take(40)));
        var left = _runs.Where(kv => kv.Value.Count > 0).Select(kv => $"{kv.Key}: {kv.Value.Count} runs not made").ToList();
        Assert.True(left.Count == 0, string.Join("\n", left));
    }

    private sealed class Replay(ReplayModels owner, string model) : IModelSession
    {
        private int _n;
        public string Name => model;
        public IReadOnlyList<string> InputNames => owner._inputs.TryGetValue(model, out var l) ? l
            : throw new NotSupportedException($"replayed model {model}: never run, so its input names are not recorded");
        public IReadOnlyList<string> OutputNames => throw new NotSupportedException("replayed model: ask for outputs by name");

        public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds)
        {
            if (!owner._runs.TryGetValue(model, out var q) || q.Count == 0)
                throw new InvalidOperationException($"{model}: run {_n} was not recorded (Python made fewer runs)");
            string file = q.Dequeue();
            var rec = Npz.Load(Path.Combine(owner._dir, file));
            string tag = $"{model}#{_n++} ({file})";
            foreach (var (k, v) in rec.Where(kv => kv.Key.StartsWith("in.")))
            {
                string name = k[3..];
                if (!feeds.TryGetValue(name, out Tensor? got))
                {
                    owner.Mismatches.Add($"{tag} {name}: not fed");
                    continue;
                }

                Compare(tag, name, v, got);
            }

            foreach (string k in feeds.Keys)
                if (!rec.ContainsKey("in." + k)) owner.Mismatches.Add($"{tag} {k}: fed but not in the recording");

            IEnumerable<string> names = outputs ?? rec.Keys.Where(k => k.StartsWith("out.")).Select(k => k[4..]);
            if (owner.Interpret.Contains(model))
            {
                InferenceSession s;
                lock (owner._sessions)
                {
                    if (!owner._sessions.TryGetValue(model, out s!))
                        owner._sessions[model] = s = new InferenceSession(Path.Combine(owner._modelDir, model));
                }

                Tensor[] all = s.Run(feeds);
                return [.. names.Select(n => all[s.OutputNames.ToList().IndexOf(n)])];
            }

            return [.. names.Select(n => rec.TryGetValue("out." + n, out Tensor? t) ? t
                : throw new InvalidOperationException($"{tag}: output {n} was not recorded"))];
        }

        private void Compare(string tag, string name, Tensor want, Tensor got)
        {
            if (!want.Shape.SequenceEqual(got.Shape))
            {
                owner.Mismatches.Add($"{tag} {name}: shape [{string.Join(",", got.Shape)}], Python [{string.Join(",", want.Shape)}]");
                return;
            }

            if (want.Type != got.Type)
            {
                owner.Mismatches.Add($"{tag} {name}: type {got.Type}, Python {want.Type}");
                return;
            }

            switch (want.Type)
            {
                case ElementType.Float:
                {
                    ReadOnlySpan<float> a = want.Floats, b = got.Floats;
                    float worst = 0;
                    int at = -1, bad = 0;
                    for (int i = 0; i < a.Length; i++)
                    {
                        float d = MathF.Abs(a[i] - b[i]);
                        if (float.IsNaN(d) ? !(float.IsNaN(a[i]) && float.IsNaN(b[i])) : d > owner.FloatTolerance) bad++;
                        if (d > worst || (float.IsNaN(d) && at < 0)) { worst = d; at = i; }
                    }

                    owner.MaxFeedError[model] = Math.Max(owner.MaxFeedError.GetValueOrDefault(model), worst);
                    if (bad > 0)
                        owner.Mismatches.Add($"{tag} {name}: {bad}/{a.Length} floats beyond {owner.FloatTolerance}, worst {worst} at {at} ({b[at]} vs {a[at]})");
                    break;
                }

                case ElementType.Int64:
                {
                    ReadOnlySpan<long> a = want.Longs, b = got.Longs;
                    int i = a.SequenceCompareTo(b) == 0 ? -1 : FirstDiff(a, b);
                    if (i >= 0) owner.Mismatches.Add($"{tag} {name}: int64 differs at {i} ({b[i]} vs {a[i]})");
                    break;
                }

                default:
                {
                    ReadOnlySpan<bool> a = want.Bools, b = got.Bools;
                    for (int i = 0; i < a.Length; i++)
                        if (a[i] != b[i]) { owner.Mismatches.Add($"{tag} {name}: bool differs at {i}"); break; }
                    break;
                }
            }
        }

        private static int FirstDiff(ReadOnlySpan<long> a, ReadOnlySpan<long> b)
        {
            for (int i = 0; i < a.Length; i++)
                if (a[i] != b[i]) return i;
            return -1;
        }
    }
}
