namespace MynaOcr.Onnx;

/// <summary>
/// A model the pipeline runs (Python: an <c>onnxruntime.InferenceSession</c> as <c>ortsess.session</c> makes it).
/// Every stage calls its models through this, which is also how the tests replay onnxruntime's recorded outputs
/// into a stage (see ReplayModels in the tests).
/// </summary>
public interface IModelSession
{
    /// <summary>The model's file name, e.g. "det.onnx" (for a multi-task model, the name the caller asked for).</summary>
    string Name { get; }

    IReadOnlyList<string> InputNames { get; }

    IReadOnlyList<string> OutputNames { get; }

    /// <summary>
    /// <c>sess.run(outputs, feeds)</c>: the named outputs (all of them, in <see cref="OutputNames"/> order, when
    /// <paramref name="outputs"/> is null). The caller owns the returned tensors.
    /// </summary>
    Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds);
}

/// <summary>
/// Opens the models of one folder (Python: <c>ortsess.session</c>, <c>mtwg.session</c>, <c>onnxlora.exists</c>).
/// A request for <c>wordgraph.onnx</c>, <c>wordgraph_tab.onnx</c>, <c>wordgraph_zh.onnx</c>, <c>glyphtree.onnx</c> or
/// <c>glyphtree_scan.onnx</c> that is not a file is served by the multi-task model next to it with its task input fixed.
/// Low-rank adapter files (<c>*.lora.npz</c>) and the experimental split / early-exit recognizers are not part of the
/// released model folder and are not supported.
/// </summary>
public class ModelProvider
{
    private static readonly Dictionary<string, (string File, string Input, long Task)> MultiTask = new()
    {
        ["wordgraph.onnx"] = ("wordgraph_mt.onnx", "task", 0),
        ["wordgraph_tab.onnx"] = ("wordgraph_mt.onnx", "task", 1),
        ["wordgraph_zh.onnx"] = ("wordgraph_mt.onnx", "task", 2),
        ["glyphtree.onnx"] = ("glyphtree_mt.onnx", "src", 0),
        ["glyphtree_scan.onnx"] = ("glyphtree_mt.onnx", "src", 1),
    };

    private readonly Dictionary<string, IModelSession> _shared = [];
    private readonly Lock _lock = new();

    /// <summary><c>mtwg.mt_path</c>: the multi-task file serving <paramref name="path"/>, or null.</summary>
    public virtual string? MultiTaskPath(string path)
    {
        string b = System.IO.Path.GetFileName(path);
        if (!MultiTask.TryGetValue(b, out var mt) || Exists(path)) return null;
        string p = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(path) ?? "", mt.File);
        return Exists(p) ? p : null;
    }

    /// <summary><c>onnxlora.exists</c>: the model is there as a file or served by a multi-task model.</summary>
    public bool ModelExists(string path) => Exists(path) || MultiTaskPath(path) is not null;

    /// <summary>Whether a file exists (overridable so a replay provider can answer from its recordings).</summary>
    public virtual bool Exists(string path) => File.Exists(path);

    /// <summary><c>ortsess.session(path, threads)</c>.</summary>
    public IModelSession Open(string path)
    {
        if (MultiTaskPath(path) is { } mt)
        {
            var spec = MultiTask[System.IO.Path.GetFileName(path)];
            IModelSession shared;
            lock (_lock)
            {
                if (!_shared.TryGetValue(mt, out shared!))
                    _shared[mt] = shared = OpenFile(mt);
            }

            return new TaskSession(shared, System.IO.Path.GetFileName(path), spec.Input, spec.Task);
        }

        if (!ShareSessions) return OpenFile(path);
        lock (_lock)
        {
            if (!_shared.TryGetValue(path, out IModelSession? s)) _shared[path] = s = OpenFile(path);
            return s;
        }
    }

    /// <summary>
    /// Open each model file once and hand every caller the same session (the converters of
    /// <see cref="MynaOCR.ConvertMany"/> share their models this way). Only for sessions whose runs are independent of
    /// each other, as this library's interpreter's are; off by default.
    /// </summary>
    public bool ShareSessions { get; init; }

    /// <summary>Opens one model file. The default runs it with this library's ONNX interpreter.</summary>
    protected virtual IModelSession OpenFile(string path) => new InterpreterSession(path);

    /// <summary>An <see cref="InferenceSession"/> as an <see cref="IModelSession"/>.</summary>
    private sealed class InterpreterSession(string path) : IModelSession
    {
        private readonly InferenceSession _s = new(path);

        public string Name { get; } = System.IO.Path.GetFileName(path);
        public IReadOnlyList<string> InputNames => _s.InputNames;
        public IReadOnlyList<string> OutputNames => _s.OutputNames;

        public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds)
        {
            Tensor[] all = _s.Run(feeds);
            if (outputs is null) return all;
            var picked = new Tensor[outputs.Count];
            for (int i = 0; i < outputs.Count; i++)
            {
                int k = IndexOf(_s.OutputNames, outputs[i]);
                picked[i] = all[k];
                all[k] = null!;
            }

            foreach (Tensor? t in all) t?.Release();
            return picked;
        }

        private static int IndexOf(IReadOnlyList<string> names, string n)
        {
            for (int i = 0; i < names.Count; i++)
                if (names[i] == n) return i;
            throw new ArgumentException($"no output {n}");
        }
    }

    /// <summary><c>mtwg.TaskSess</c>: the multi-task model with its task input fixed.</summary>
    private sealed class TaskSession(IModelSession inner, string name, string input, long task) : IModelSession
    {
        public string Name => name;
        public IReadOnlyList<string> InputNames => [.. inner.InputNames.Where(n => n != input)];   // lazily: a replayed model has no input names
        public IReadOnlyList<string> OutputNames => inner.OutputNames;

        public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds)
        {
            var f = new Dictionary<string, Tensor>(feeds) { [input] = Tensor.FromLongs([task], 1) };
            return inner.Run(outputs, f);
        }
    }
}
