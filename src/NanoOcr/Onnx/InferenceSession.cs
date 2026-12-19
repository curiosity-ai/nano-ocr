using System.Diagnostics;

namespace NanoOcr.Onnx;

/// <summary>
/// Runs an ONNX graph with this library's own kernels — the replacement for ONNX Runtime's
/// <c>InferenceSession</c>. Nodes run in the file's topological order; every intermediate tensor
/// goes back to the pool at its last use.
/// </summary>
public sealed class InferenceSession
{
    private readonly OnnxGraph _graph;
    private readonly Dictionary<string, int> _lastUse = new(StringComparer.Ordinal);
    private readonly HashSet<string> _graphOutputs;
    private readonly Dictionary<string, Tensor> _constants = new(StringComparer.Ordinal);
    private readonly List<OnnxNode> _nodes = [];
    private readonly Operators.Kernel[] _kernels;
    private readonly List<OnnxNode> _fusedNodes;
    private readonly Operators.Kernel[] _fusedKernels;

    private readonly string[] _inputs;

    /// <summary>Creates a session over a parsed model.</summary>
    public InferenceSession(OnnxModel model)
        : this(model, model.Graph, null)
    {
    }

    /// <summary>
    /// A session over <paramref name="graph"/>. For a control-flow subgraph, <paramref name="outer"/> is the
    /// enclosing graph's constants: a name the subgraph reads from the outer scope becomes one of this
    /// session's constants when the outer graph holds it as a constant, and an input otherwise (the
    /// <c>If</c> node passes those in, see <see cref="ControlFlow"/>).
    /// </summary>
    private InferenceSession(OnnxModel model, OnnxGraph graph, IReadOnlyDictionary<string, Tensor>? outer)
    {
        Model = model;
        _graph = graph;
        foreach (var (name, t) in _graph.Initializers)
        {
            _constants[name] = t;
        }

        var inputs = _graph.Inputs.Select(i => i.Name).ToList();
        if (outer is not null)
        {
            foreach (string name in ControlFlow.FreeNames(graph))
            {
                if (outer.TryGetValue(name, out Tensor? c))
                {
                    _constants[name] = c;
                }
                else
                {
                    inputs.Add(name);
                }
            }
        }

        _inputs = [.. inputs];

        foreach (OnnxNode node in _graph.Nodes)
        {
            if (node.OpType == "Constant" && node.Domain is "" or "ai.onnx")
            {
                _constants[node.Outputs[0]] = ConstantValue(node).Pin();
                continue;
            }

            _nodes.Add(node);
        }

        FoldConstants();
        for (int i = 0; i < _nodes.Count; i++)
        {
            if (_nodes[i].OpType == "If" && _nodes[i].Domain is "" or "ai.onnx")
            {
                _nodes[i] = ControlFlow.BindIf(_nodes[i], g =>
                {
                    var branch = new InferenceSession(model, g, _constants);
                    _branches.Add(branch);
                    return branch;
                });
            }
            else if (_nodes[i].OpType == "Loop" && _nodes[i].Domain is "" or "ai.onnx")
            {
                _nodes[i] = ControlFlow.BindLoop(_nodes[i], g =>
                {
                    var body = new InferenceSession(model, g, _constants);
                    _branches.Add(body);
                    return body;
                });
            }
        }

        _kernels = new Operators.Kernel[_nodes.Count];
        for (int i = 0; i < _nodes.Count; i++)
        {
            OnnxNode node = _nodes[i];
            _kernels[i] = Operators.Resolve(node)
                ?? throw new NotSupportedException($"ONNX operator '{node.OpType}' (node '{node.Name}') is not implemented.");
            foreach (string input in node.Inputs)
            {
                if (input.Length > 0)
                {
                    _lastUse[input] = i;
                }
            }
        }

        _graphOutputs = new HashSet<string>(_graph.Outputs.Select(o => o.Name), StringComparer.Ordinal);
        _fusedNodes = FuseMatMulBias(FuseGatherExpanded(FuseSoftmaxPeak(FuseMatMulSoftmax(FuseConvChain(Fuse(_nodes, _graphOutputs, _constants), _graphOutputs, _constants), _graphOutputs, _constants), _graphOutputs, _constants), _graphOutputs), _graphOutputs, _constants);
        _fusedKernels = _fusedNodes.Select(n => Operators.Resolve(n)!).ToArray();
        _plan = new Lazy<Plan>(() => BuildPlan(_nodes));
        _fusedPlan = new Lazy<Plan>(() => BuildPlan(_fusedNodes));
        InputNames = _inputs;
        OutputNames = _graph.Outputs.Select(o => o.Name).ToArray();
    }

    /// <summary>Creates a session from a model file.</summary>
    public InferenceSession(string path)
        : this(OnnxModel.Load(path))
    {
    }

    /// <summary>The model this session runs.</summary>
    public OnnxModel Model { get; }

    /// <summary>Names of the graph inputs, in declaration order.</summary>
    public IReadOnlyList<string> InputNames { get; }

    /// <summary>Names of the graph outputs, in declaration order.</summary>
    public IReadOnlyList<string> OutputNames { get; }

    /// <summary>Nodes that execute (constants folded away), in order, before fusion.</summary>
    public IReadOnlyList<OnnxNode> Nodes => _nodes;

    /// <summary>The nodes a run without an observer executes: <see cref="Nodes"/> after fusion.</summary>
    public IReadOnlyList<OnnxNode> FusedNodes => _fusedNodes;

    /// <summary>Accumulates time per operator type when set (thread-safe; concurrent runs add up).</summary>
    public Dictionary<string, double>? Profile
    {
        get => _profile;
        set
        {
            _profile = value;
            foreach (InferenceSession branch in _branches)
            {
                branch.Profile = value;
            }
        }
    }

    private Dictionary<string, double>? _profile;
    private readonly List<InferenceSession> _branches = [];

    /// <summary>
    /// Runs the graph. Returns the graph outputs, in <see cref="OutputNames"/> order. The caller
    /// owns the returned tensors (and may <see cref="Tensor.Release"/> them).
    /// </summary>
    /// <param name="inputs">Graph inputs by name. They are not released.</param>
    /// <param name="observer">
    /// Called with every node output as it is produced (name, tensor), before anything is
    /// released — the hook the per-layer parity tests use. A run with an observer executes the
    /// graph as written, without fusion, so that every node output exists.
    /// </param>
    public Tensor[] Run(IReadOnlyDictionary<string, Tensor> inputs, Action<string, Tensor>? observer = null) =>
        observer is null && !Unfused.Value ? Run(inputs, _fusedNodes, _fusedKernels, _fusedPlan.Value, null) : Run(inputs, _nodes, _kernels, _plan.Value, observer);

    /// <summary>Runs the graph as written, without fusion (for comparing the two), control-flow branches included.</summary>
    public Tensor[] RunUnfused(IReadOnlyDictionary<string, Tensor> inputs)
    {
        bool outer = Unfused.Value;
        Unfused.Value = true;
        try
        {
            return Run(inputs, _nodes, _kernels, _plan.Value, null);
        }
        finally
        {
            Unfused.Value = outer;
        }
    }

    /// <summary>Set while <see cref="RunUnfused"/> runs, so an <c>If</c> branch runs unfused too.</summary>
    private static readonly AsyncLocal<bool> Unfused = new();

    private Tensor[] Run(IReadOnlyDictionary<string, Tensor> inputs, List<OnnxNode> nodes, Operators.Kernel[] kernels, Plan plan, Action<string, Tensor>? observer)
    {
        var values = new Tensor?[plan.SlotCount];
        var owned = new bool[plan.SlotCount];
        foreach (var (slot, t) in plan.Constants)
        {
            values[slot] = t;
        }

        for (int i = 0; i < _inputs.Length; i++)
        {
            string name = _inputs[i];
            if (!inputs.TryGetValue(name, out Tensor? t))
            {
                throw new ArgumentException($"Missing graph input '{name}'.", nameof(inputs));
            }

            values[plan.InputSlots[i]] = t;
        }

        if (observer is not null)
        {
            foreach (string name in _folded)
            {
                observer(name, _constants[name]);
            }
        }

        var args = new List<Tensor?>(8);
        for (int i = 0; i < nodes.Count; i++)
        {
            OnnxNode node = nodes[i];
            int[] ins = plan.NodeInputs[i];
            args.Clear();
            for (int k = 0; k < ins.Length; k++)
            {
                int slot = ins[k];
                if (slot < 0)
                {
                    args.Add(null);
                    continue;
                }

                args.Add(values[slot] ?? throw new InvalidOperationException(
                    $"Node '{node.Name}' ({node.OpType}) reads '{node.Inputs[k]}', which no node produced."));
            }

            long start = Profile is null ? 0 : Stopwatch.GetTimestamp();
            Tensor[] results;
            try
            {
                results = kernels[i](node, args);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                string shapes = string.Join(", ", args.Select(a => a?.ToString() ?? "-"));
                throw new InvalidOperationException($"Node '{node.Name}' ({node.OpType}) failed on inputs {shapes}: {e.Message}", e);
            }

            if (Profile is not null)
            {
                double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                string key = node.OpType is "MatMul" or "Transpose" or "Gather" or "GatherElements" or "ScatterElements" or "Expand" or "ReduceSum" or "Where" or "Attention" or "TopK" ? $"{node.OpType} {string.Join("x", args[0]!.Shape)}*{string.Join("x", args.Count > 1 && args[1] is not null ? args[1]!.Shape : [])}" : node.OpType is "Mul" ? $"Mul {string.Join("x", args[0]!.Shape)}*{string.Join("x", args[1]!.Shape)}" : node.OpType == "Conv"
                    ? $"Conv {string.Join("x", node.Ints("kernel_shape") ?? [])} g{node.Int("group", 1)} {string.Join("x", args[0]!.Shape)}"
                    : node.OpType;
                Dictionary<string, double>? profile = Profile;
                if (profile is not null)
                {
                    // Runs of one session may be concurrent (the recognizer's batches are).
                    lock (profile)
                    {
                        profile[key] = profile.GetValueOrDefault(key) + ms;
                        profile["#" + key] = profile.GetValueOrDefault("#" + key) + 1;
                    }
                }
            }

            int[] outs = plan.NodeOutputs[i];
            for (int o = 0; o < outs.Length && o < results.Length; o++)
            {
                int slot = outs[o];
                if (slot < 0)
                {
                    results[o].Release();
                    continue;
                }

                observer?.Invoke(node.Outputs[o], results[o]);
                if (plan.LastUse[slot] < 0 && !plan.IsOutput[slot])
                {
                    results[o].Release();
                    continue;
                }

                values[slot] = results[o];
                owned[slot] = true;
            }

            // Release every input whose last reader was this node.
            foreach (int slot in plan.Frees[i])
            {
                if (owned[slot])
                {
                    values[slot]!.Release();
                    values[slot] = null;
                    owned[slot] = false;
                }
            }
        }

        var outputs = new Tensor[plan.OutputSlots.Length];
        for (int o = 0; o < outputs.Length; o++)
        {
            int slot = plan.OutputSlots[o];
            outputs[o] = values[slot] ?? throw new InvalidOperationException($"Output '{_graph.Outputs[o].Name}' was not produced.");
            owned[slot] = false;
        }

        for (int slot = 0; slot < owned.Length; slot++)
        {
            if (owned[slot])
            {
                values[slot]!.Release();
            }
        }

        return outputs;
    }

    /// <summary>
    /// The graph compiled to integer value slots: each node's input and output slots, the slots it
    /// frees, the constants and the graph's inputs and outputs — so a run indexes arrays instead
    /// of hashing names, which matters for the math decoder's 600-node step graph run per token.
    /// </summary>
    private sealed class Plan
    {
        public int SlotCount;
        public List<(int Slot, Tensor Value)> Constants = [];
        public int[] InputSlots = [];
        public int[] OutputSlots = [];
        public int[][] NodeInputs = [];
        public int[][] NodeOutputs = [];
        public int[][] Frees = [];
        public int[] LastUse = [];
        public bool[] IsOutput = [];
    }

    private readonly Lazy<Plan> _plan;
    private readonly Lazy<Plan> _fusedPlan;
    private readonly List<string> _folded = [];

    /// <summary>Node outputs computed once at load because every input was constant.</summary>
    public IReadOnlyList<string> FoldedValues => _folded;

    private Plan BuildPlan(List<OnnxNode> nodes)
    {
        var slots = new Dictionary<string, int>(StringComparer.Ordinal);
        int Slot(string name)
        {
            if (!slots.TryGetValue(name, out int s))
            {
                s = slots.Count;
                slots[name] = s;
            }

            return s;
        }

        var plan = new Plan();
        foreach (var (name, t) in _constants)
        {
            plan.Constants.Add((Slot(name), t));
        }

        plan.InputSlots = _inputs.Select(Slot).ToArray();
        plan.NodeInputs = nodes.Select(n => n.Inputs.Select(x => x.Length == 0 ? -1 : Slot(x)).ToArray()).ToArray();
        plan.NodeOutputs = nodes.Select(n => n.Outputs.Select(x => x.Length == 0 ? -1 : Slot(x)).ToArray()).ToArray();
        plan.OutputSlots = _graph.Outputs.Select(o => Slot(o.Name)).ToArray();
        plan.SlotCount = slots.Count;
        plan.LastUse = new int[plan.SlotCount];
        Array.Fill(plan.LastUse, -1);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (int s in plan.NodeInputs[i])
            {
                if (s >= 0)
                {
                    plan.LastUse[s] = i;
                }
            }
        }

        plan.IsOutput = new bool[plan.SlotCount];
        foreach (int s in plan.OutputSlots)
        {
            plan.IsOutput[s] = true;
        }

        var frees = Enumerable.Range(0, nodes.Count).Select(_ => new List<int>()).ToArray();
        for (int s = 0; s < plan.SlotCount; s++)
        {
            if (plan.LastUse[s] >= 0 && !plan.IsOutput[s])
            {
                frees[plan.LastUse[s]].Add(s);
            }
        }

        plan.Frees = frees.Select(f => f.ToArray()).ToArray();
        return plan;
    }

    /// <summary>
    /// Folds the element-wise nodes that follow a convolution into it — what ONNX Runtime's
    /// <c>ConvActivationFusion</c> and <c>ConvAddFusion</c> do: <c>Conv → Add(residual)</c> and
    /// <c>Conv [→ Add] → HardSwish | Relu | Sigmoid</c>, wherever each intermediate value has
    /// exactly one reader and is not a graph output. The convolution then applies the residual and
    /// the activation to each stretch of its output while it is still in cache (see
    /// <c>Operators.Epilogue</c>): the same operations in the same order, so the outputs are
    /// identical, minus a full write and re-read of every intermediate tensor. The fused node takes
    /// the place of the last node it absorbed, where the residual is known to exist.
    /// </summary>
    private static List<OnnxNode> Fuse(List<OnnxNode> nodes, HashSet<string> graphOutputs, Dictionary<string, Tensor> constants)
    {
        var readers = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (string input in nodes[i].Inputs)
            {
                if (input.Length > 0)
                {
                    (readers.TryGetValue(input, out var l) ? l : readers[input] = []).Add(i);
                }
            }
        }

        bool SoleReader(string value, out int reader)
        {
            reader = -1;
            if (graphOutputs.Contains(value) || !readers.TryGetValue(value, out var l) || l.Count != 1)
            {
                return false;
            }

            reader = l[0];
            return true;
        }

        static bool Default(OnnxNode n) => n.Domain is "" or "ai.onnx";
        var producer = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (string o in nodes[i].Outputs)
            {
                producer[o] = i;
            }
        }

        var removed = new bool[nodes.Count];
        var replacement = new OnnxNode?[nodes.Count];
        for (int i = 0; i < nodes.Count; i++)
        {
            OnnxNode conv = nodes[i];
            if (conv.OpType != "Conv" || !Default(conv) || conv.Outputs.Count != 1 || conv.Inputs.Count > 3 || removed[i])
            {
                continue;
            }

            string value = conv.Outputs[0];
            int at = i;
            string? residual = null, gate = null, mask = null, scale = null, input = conv.Inputs[0];
            string act = "";

            // Input side: Mul(x, sigmoid(...)) read only by this convolution — a squeeze-excite
            // gate, applied per input channel while the product packs its input.
            if (producer.TryGetValue(input, out int gi) && !removed[gi] && nodes[gi] is { OpType: "Mul" } mul && Default(mul)
                && mul.Inputs.Count == 2 && SoleReader(input, out int gr) && gr == i)
            {
                int side = Array.FindIndex([.. mul.Inputs], v => producer.TryGetValue(v, out int pi) && nodes[pi].OpType == "Sigmoid");
                if (side >= 0 && mul.Inputs[0] != mul.Inputs[1])
                {
                    gate = mul.Inputs[side];
                    input = mul.Inputs[1 - side];
                    removed[gi] = true;
                }
            }
            // Mul(y, s) with a constant s of one value per output channel ([M, 1, 1], the scale of a bias-free
            // convolution): applied to each finished stretch before anything else that follows.
            if (SoleReader(value, out int j) && !removed[j] && nodes[j].OpType == "Mul" && Default(nodes[j]) && nodes[j].Inputs.Count == 2
                && nodes[j].Inputs[0] != nodes[j].Inputs[1] && constants.TryGetValue(nodes[j].Inputs[0] == value ? nodes[j].Inputs[1] : nodes[j].Inputs[0], out Tensor? sc)
                && IsChannelScale(sc, constants.TryGetValue(conv.Inputs[1], out Tensor? w) ? w : null))
            {
                scale = nodes[j].Inputs[0] == value ? nodes[j].Inputs[1] : nodes[j].Inputs[0];
                removed[at] = at != i || removed[at];
                value = nodes[j].Outputs[0];
                at = j;
            }

            if (SoleReader(value, out j) && !removed[j] && nodes[j].OpType == "Add" && Default(nodes[j]) && nodes[j].Inputs.Count == 2
                && nodes[j].Inputs[0] != nodes[j].Inputs[1])
            {
                residual = nodes[j].Inputs[0] == value ? nodes[j].Inputs[1] : nodes[j].Inputs[0];
                removed[at] = at != i || removed[at];
                value = nodes[j].Outputs[0];
                at = j;
            }

            if (SoleReader(value, out j) && !removed[j] && nodes[j].OpType is "HardSwish" or "Relu" or "Sigmoid" && Default(nodes[j]))
            {
                act = nodes[j].OpType;
                removed[at] = at != i || removed[at];
                value = nodes[j].Outputs[0];
                at = j;
            }

            // Output side: Mul(y, mask) — a sequence mask, applied as each stretch is finished.
            if (act != "Sigmoid" && SoleReader(value, out j) && !removed[j] && nodes[j].OpType == "Mul" && Default(nodes[j])
                && nodes[j].Inputs.Count == 2 && nodes[j].Inputs[0] != nodes[j].Inputs[1])
            {
                mask = nodes[j].Inputs[0] == value ? nodes[j].Inputs[1] : nodes[j].Inputs[0];
                removed[at] = at != i || removed[at];
                value = nodes[j].Outputs[0];
                at = j;
            }

            if (at == i && gate is null)
            {
                continue;
            }

            var fused = new OnnxNode { Name = conv.Name, OpType = "Conv", Domain = conv.Domain };
            fused.Inputs.Add(input);
            fused.Inputs.AddRange(conv.Inputs.Skip(1));
            string?[] extra = [residual, gate, mask, scale];
            int last = Array.FindLastIndex(extra, e => e is not null);
            if (last >= 0)
            {
                while (fused.Inputs.Count < 3)
                {
                    fused.Inputs.Add("");
                }

                for (int e = 0; e <= last; e++)
                {
                    fused.Inputs.Add(extra[e] ?? "");
                }
            }

            fused.Outputs.Add(value);
            foreach (var (k, a) in conv.Attributes)
            {
                fused.Attributes[k] = a;
            }

            if (act.Length > 0)
            {
                fused.Attributes[Operators.FusedActivation] = new OnnxAttribute { Name = Operators.FusedActivation, S = act };
            }

            removed[i] = true;
            if (residual is not null)
            {
                removed[readers[conv.Outputs[0]][0]] = true;
            }

            removed[at] = true;
            replacement[at] = fused;
        }

        var result = new List<OnnxNode>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++)
        {
            if (replacement[i] is not null)
            {
                result.Add(replacement[i]!);
            }
            else if (!removed[i])
            {
                result.Add(nodes[i]);
            }
        }

        return result;
    }

    /// <summary>
    /// Two or more convolutions over single channels in a row — a one-channel stem with several filters or a depthwise
    /// convolution, then depthwise convolutions with one filter per channel — each with at most a fused activation
    /// (not a sigmoid) and each read only by the next, become one <c>ConvChain</c> (see <c>Operators.ConvChain</c>),
    /// computed a band of rows at a time. It takes the place of the last convolution.
    /// </summary>
    private static List<OnnxNode> FuseConvChain(List<OnnxNode> nodes, HashSet<string> graphOutputs, Dictionary<string, Tensor> constants)
    {
        var readers = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (string input in nodes[i].Inputs.Where(v => v.Length > 0))
            {
                (readers.TryGetValue(input, out var l) ? l : readers[input] = []).Add(i);
            }
        }

        int Sole(string v) => !graphOutputs.Contains(v) && readers.TryGetValue(v, out var l) && l.Count == 1 ? l[0] : -1;

        // A plain 2-D convolution with constant weights and nothing fused but an activation; its weights' shape.
        int[]? Weights(OnnxNode n)
        {
            if (n.OpType != "Conv" || n.Domain is not ("" or "ai.onnx") || n.Inputs.Count is < 2 or > 3 || n.Outputs.Count != 1
                || n.Str(Operators.FusedActivation, "") == "Sigmoid" || n.Str("auto_pad", "NOTSET") != "NOTSET"
                || !constants.TryGetValue(n.Inputs[1], out Tensor? w) || w.Rank != 4 || w.Shape[1] != 1
                || n.Inputs.Count == 3 && n.Inputs[2].Length > 0 && !constants.ContainsKey(n.Inputs[2]))
            {
                return null;
            }

            return w.Shape;
        }

        var removed = new bool[nodes.Count];
        var replacement = new OnnxNode?[nodes.Count];
        for (int i = 0; i < nodes.Count; i++)
        {
            if (removed[i] || Weights(nodes[i]) is not { } w0)
            {
                continue;
            }

            // First: a one-channel stem (group 1, weights [M, 1, kh, kw]) or a depthwise convolution (group = M).
            long g0 = nodes[i].Int("group", 1);
            if (g0 != 1 && g0 != w0[0])
            {
                continue;
            }

            var chain = new List<int> { i };
            int channels = w0[0];
            while (Sole(nodes[chain[^1]].Outputs[0]) is var next and >= 0 && !removed[next] && Weights(nodes[next]) is { } w
                && nodes[next].Inputs[0] == nodes[chain[^1]].Outputs[0] && w[0] == channels && nodes[next].Int("group", 1) == channels)
            {
                chain.Add(next);
            }

            if (chain.Count < 2)
            {
                continue;
            }

            OnnxNode lastNode = nodes[chain[^1]];
            var fused = new OnnxNode { Name = lastNode.Name + "/ConvChain", OpType = "ConvChain", Domain = Operators.FusedDomain };
            fused.Inputs.Add(nodes[i].Inputs[0]);
            foreach (int c in chain)
            {
                fused.Inputs.Add(nodes[c].Inputs[1]);
                fused.Inputs.Add(nodes[c].Inputs.Count > 2 ? nodes[c].Inputs[2] : "");
                removed[c] = true;
            }

            fused.Outputs.Add(lastNode.Outputs[0]);
            fused.Stages = [.. chain.Select(c => nodes[c])];
            replacement[chain[^1]] = fused;
        }

        var result = new List<OnnxNode>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++)
        {
            if (replacement[i] is not null)
            {
                result.Add(replacement[i]!);
            }
            else if (!removed[i])
            {
                result.Add(nodes[i]);
            }
        }

        return result;
    }

    /// <summary>
    /// <c>MatMul(a, b) [→ Div(·, s) | Mul(·, s)] [→ Where(mask, f, ·)] → Softmax → MatMul(·, v)</c>, with constant scalars <c>s</c>
    /// and <c>f</c> and every
    /// intermediate read only by the next node, becomes one <c>MatMulSoftmax</c> (see <c>Operators.MatMulSoftmax</c>),
    /// which computes the same values a block of query rows at a time. It takes the place of the second product.
    /// </summary>
    private static List<OnnxNode> FuseMatMulSoftmax(List<OnnxNode> nodes, HashSet<string> graphOutputs, Dictionary<string, Tensor> constants)
    {
        var readers = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (string input in nodes[i].Inputs.Where(v => v.Length > 0))
            {
                (readers.TryGetValue(input, out var l) ? l : readers[input] = []).Add(i);
            }
        }

        int Sole(string v) => !graphOutputs.Contains(v) && readers.TryGetValue(v, out var l) && l.Count == 1 ? l[0] : -1;
        static bool Default(OnnxNode n) => n.Domain is "" or "ai.onnx";
        var removed = new bool[nodes.Count];
        var replacement = new OnnxNode?[nodes.Count];
        for (int i = 0; i < nodes.Count; i++)
        {
            OnnxNode mm = nodes[i];
            if (mm.OpType != "MatMul" || !Default(mm) || removed[i] || mm.Inputs.Count != 2 || mm.Outputs.Count != 1)
            {
                continue;
            }

            int at = Sole(mm.Outputs[0]);
            if (at < 0)
            {
                continue;
            }

            string? scalar = null, scaleOp = "";
            int scaleNode = -1;
            if (nodes[at] is { OpType: "Div" or "Mul" } sc && Default(sc) && sc.Inputs.Count == 2
                && (sc.Inputs[0] == mm.Outputs[0] || sc.OpType == "Mul" && sc.Inputs[1] == mm.Outputs[0]) && sc.Inputs[0] != sc.Inputs[1])
            {
                string other = sc.Inputs[0] == mm.Outputs[0] ? sc.Inputs[1] : sc.Inputs[0];
                if (!constants.TryGetValue(other, out Tensor? c) || c.Type != ElementType.Float || c.Length != 1)
                {
                    continue;
                }

                scalar = other;
                scaleOp = sc.OpType;
                scaleNode = at;
                at = Sole(sc.Outputs[0]);
                if (at < 0)
                {
                    continue;
                }
            }

            // Where(cond, fill, scores) with a constant scalar fill: the graph models' key mask.
            string? cond = null, fill = null;
            int whereNode = -1;
            string scoresValue = scaleNode >= 0 ? nodes[scaleNode].Outputs[0] : mm.Outputs[0];
            if (nodes[at] is { OpType: "Where" } wh && Default(wh) && wh.Inputs.Count == 3 && wh.Inputs[2] == scoresValue
                && wh.Inputs[0] != scoresValue && wh.Inputs[1] != scoresValue
                && constants.TryGetValue(wh.Inputs[1], out Tensor? f) && f.Type == ElementType.Float && f.Length == 1)
            {
                cond = wh.Inputs[0];
                fill = wh.Inputs[1];
                whereNode = at;
                at = Sole(wh.Outputs[0]);
                if (at < 0)
                {
                    continue;
                }
            }

            if (nodes[at] is not { OpType: "Softmax" } softmax || !Default(softmax) || softmax.Outputs.Count != 1)
            {
                continue;
            }

            int second = Sole(softmax.Outputs[0]);
            if (second < 0 || nodes[second] is not { OpType: "MatMul" } mm2 || !Default(mm2) || mm2.Inputs.Count != 2
                || mm2.Inputs[0] != softmax.Outputs[0] || mm2.Inputs[1] == softmax.Outputs[0])
            {
                continue;
            }

            var fused = new OnnxNode { Name = mm2.Name + "/MatMulSoftmax", OpType = "MatMulSoftmax", Domain = Operators.FusedDomain };
            fused.Inputs.AddRange([mm.Inputs[0], mm.Inputs[1], mm2.Inputs[1]]);
            fused.Inputs.Add(scalar ?? "");
            if (scalar is not null)
            {
                fused.Attributes[Operators.FusedScaleOp] = new OnnxAttribute { Name = Operators.FusedScaleOp, S = scaleOp };
            }

            if (cond is not null)
            {
                fused.Inputs.AddRange([cond, fill!]);
            }

            fused.Attributes["axis"] = new OnnxAttribute { Name = "axis", I = softmax.Int("axis", -1) };
            fused.Outputs.Add(mm2.Outputs[0]);
            removed[i] = true;
            if (scaleNode >= 0)
            {
                removed[scaleNode] = true;
            }

            if (whereNode >= 0)
            {
                removed[whereNode] = true;
            }

            removed[at] = true;
            removed[second] = true;
            replacement[second] = fused;
        }

        var result = new List<OnnxNode>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++)
        {
            if (replacement[i] is not null)
            {
                result.Add(replacement[i]!);
            }
            else if (!removed[i])
            {
                result.Add(nodes[i]);
            }
        }

        return result;
    }

    /// <summary>
    /// A constant that multiplies each output channel of a convolution with weights <paramref name="weight"/> by one
    /// value: as many elements as output channels, on the channel axis once broadcast against the output
    /// (<c>[M, 1, 1]</c> for a 2-D convolution, <c>[M, 1]</c> for a 1-D one, leading ones allowed).
    /// </summary>
    private static bool IsChannelScale(Tensor s, Tensor? weight)
    {
        if (weight is null || s.Type != ElementType.Float || s.Length != weight.Shape[0] || s.Rank > weight.Rank)
        {
            return false;
        }

        // Right-aligned against the output [N, M, spatial...]: the spatial axes (weight rank - 2) must be 1.
        int spatial = weight.Rank - 2;
        for (int d = 0; d < s.Rank; d++)
        {
            int fromEnd = s.Rank - 1 - d;
            if (fromEnd < spatial ? s.Shape[d] != 1 : fromEnd == spatial ? s.Shape[d] != weight.Shape[0] : s.Shape[d] != 1)
            {
                return false;
            }
        }

        return s.Rank > spatial;
    }

    /// <summary>
    /// Replaces the CTC head's tail — <c>Y = Transpose(X, [0,2,1])</c> read by <c>ReduceMax(Y, -1)</c>,
    /// <c>ArgMax(Y, -1)</c> and <c>Sub(Y, Unsqueeze(max, -1)) → Exp → ReduceSum(-1)</c>, all without
    /// kept dimensions — with one <c>SoftmaxPeak</c> over <c>X</c> (see <c>Operators.SoftmaxPeak</c>)
    /// that yields the max, the arg-max and the sum of exponentials.
    /// </summary>
    private static List<OnnxNode> FuseSoftmaxPeak(List<OnnxNode> nodes, HashSet<string> graphOutputs, Dictionary<string, Tensor> constants)
    {
        var readers = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (string input in nodes[i].Inputs)
            {
                if (input.Length > 0)
                {
                    (readers.TryGetValue(input, out var l) ? l : readers[input] = []).Add(i);
                }
            }
        }

        List<int> Readers(string v) => readers.TryGetValue(v, out var l) ? l : [];
        bool Private(string v) => !graphOutputs.Contains(v);
        bool LastAxis(OnnxNode n, int inputIndex, string attr)
        {
            long[]? axes = n.Inputs.Count > inputIndex && n.Inputs[inputIndex].Length > 0
                ? constants.TryGetValue(n.Inputs[inputIndex], out Tensor? c) ? c.ToLongArray() : null
                : n.Ints(attr);
            return axes is [-1] or [2];
        }

        bool NoKeep(OnnxNode n) => n.Int("keepdims", 1) == 0;
        for (int i = 0; i < nodes.Count; i++)
        {
            OnnxNode tr = nodes[i];
            if (tr.OpType != "Transpose" || tr.Ints("perm") is not [0, 2, 1] || !Private(tr.Outputs[0]))
            {
                continue;
            }

            string y = tr.Outputs[0];
            List<int> ys = Readers(y);
            if (ys.Count != 3)
            {
                continue;
            }

            OnnxNode? rmax = null, amax = null, sub = null;
            foreach (int r in ys)
            {
                OnnxNode n = nodes[r];
                if (n.OpType == "ReduceMax" && n.Inputs[0] == y && NoKeep(n) && LastAxis(n, 1, "axes"))
                {
                    rmax = n;
                }
                else if (n.OpType == "ArgMax" && n.Inputs[0] == y && NoKeep(n) && n.Int("axis", 0) is -1 or 2 && n.Int("select_last_index", 0) == 0)
                {
                    amax = n;
                }
                else if (n.OpType == "Sub" && n.Inputs[0] == y && n.Inputs[1] != y)
                {
                    sub = n;
                }
            }

            if (rmax is null || amax is null || sub is null)
            {
                continue;
            }

            int ui = nodes.FindIndex(n => n.Outputs.Count == 1 && n.Outputs[0] == sub.Inputs[1]);
            if (ui < 0 || nodes[ui].OpType != "Unsqueeze" || nodes[ui].Inputs[0] != rmax.Outputs[0] || !LastAxis(nodes[ui], 1, "axes")
                || Readers(nodes[ui].Outputs[0]).Count != 1 || !Private(nodes[ui].Outputs[0]))
            {
                continue;
            }

            List<int> subReaders = Readers(sub.Outputs[0]);
            if (subReaders.Count != 1 || !Private(sub.Outputs[0]) || nodes[subReaders[0]].OpType != "Exp")
            {
                continue;
            }

            OnnxNode exp = nodes[subReaders[0]];
            List<int> expReaders = Readers(exp.Outputs[0]);
            if (expReaders.Count != 1 || !Private(exp.Outputs[0]))
            {
                continue;
            }

            OnnxNode rsum = nodes[expReaders[0]];
            if (rsum.OpType != "ReduceSum" || !NoKeep(rsum) || !LastAxis(rsum, 1, "axes"))
            {
                continue;
            }

            var fused = new OnnxNode { Name = tr.Name + "/SoftmaxPeak", OpType = "SoftmaxPeak", Domain = Operators.FusedDomain };
            fused.Inputs.Add(tr.Inputs[0]);
            fused.Outputs.AddRange([rmax.Outputs[0], amax.Outputs[0], rsum.Outputs[0]]);
            var gone = new HashSet<OnnxNode>([tr, rmax, amax, sub, nodes[ui], exp, rsum]);

            // A plain 1×1, rank-3 convolution read only by the transpose (the CTC head itself)
            // folds in too, so its logits never reach memory.
            int ci = nodes.FindIndex(n => n.Outputs.Count == 1 && n.Outputs[0] == tr.Inputs[0]);
            if (ci >= 0 && nodes[ci] is { OpType: "Conv" } conv && Readers(conv.Outputs[0]).Count == 1 && Private(conv.Outputs[0])
                && conv.Inputs.Count <= 3 && !conv.Attributes.ContainsKey(Operators.FusedActivation)
                && conv.Int("group", 1) == 1 && conv.Ints("kernel_shape") is [1] && (conv.Ints("strides") ?? [1]) is [1]
                && (conv.Ints("pads") ?? [0, 0]) is [0, 0] && (conv.Ints("dilations") ?? [1]) is [1])
            {
                fused.OpType = "ConvSoftmaxPeak";
                fused.Inputs.Clear();
                fused.Inputs.AddRange(conv.Inputs);
                gone.Add(conv);
            }
            int at = gone.Max(n => nodes.IndexOf(n));
            var result = new List<OnnxNode>(nodes.Count);
            for (int k = 0; k < nodes.Count; k++)
            {
                if (k == at)
                {
                    result.Add(fused);
                }
                else if (!gone.Contains(nodes[k]))
                {
                    result.Add(nodes[k]);
                }
            }

            return result;
        }

        return nodes;
    }

    /// <summary>
    /// <c>MatMul(A, W) → Add(bias) [→ Relu]</c>, with a constant 1-D bias as long as the product's last axis and each
    /// intermediate read by nothing else, becomes one <c>MatMulBias</c>: the product, then bias and activation applied
    /// row by row while the row is in cache (see <c>Operators.MatMulBias</c>) — the same operations, each rounded once,
    /// so the result is identical, minus two passes and two tensors per transformer projection.
    /// </summary>
    private static List<OnnxNode> FuseMatMulBias(List<OnnxNode> nodes, HashSet<string> graphOutputs, Dictionary<string, Tensor> constants)
    {
        var readers = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (string input in nodes[i].Inputs.Where(v => v.Length > 0))
            {
                (readers.TryGetValue(input, out var l) ? l : readers[input] = []).Add(i);
            }
        }

        int Sole(string v) => !graphOutputs.Contains(v) && readers.TryGetValue(v, out var l) && l.Count == 1 ? l[0] : -1;
        static bool Default(OnnxNode n) => n.Domain is "" or "ai.onnx";
        var removed = new bool[nodes.Count];
        var replacement = new OnnxNode?[nodes.Count];
        for (int i = 0; i < nodes.Count; i++)
        {
            OnnxNode mm = nodes[i];
            if (mm.OpType != "MatMul" || !Default(mm) || removed[i] || !constants.TryGetValue(mm.Inputs[1], out Tensor? w) || w.Rank != 2)
            {
                continue;
            }

            int a = Sole(mm.Outputs[0]);
            if (a < 0 || nodes[a] is not { OpType: "Add" } add || !Default(add) || add.Inputs.Count != 2)
            {
                continue;
            }

            string bias = add.Inputs[0] == mm.Outputs[0] ? add.Inputs[1] : add.Inputs[0];
            if (bias == mm.Outputs[0] || !constants.TryGetValue(bias, out Tensor? b) || b.Rank != 1 || b.Shape[0] != w.Shape[1] || b.Type != ElementType.Float)
            {
                continue;
            }

            var fused = new OnnxNode { Name = mm.Name + "/MatMulBias", OpType = "MatMulBias", Domain = Operators.FusedDomain };
            fused.Inputs.AddRange([mm.Inputs[0], mm.Inputs[1], bias]);
            string output = add.Outputs[0];
            int at = a;
            int r = Sole(output);
            if (r >= 0 && nodes[r] is { OpType: "Relu" } relu && Default(relu))
            {
                fused.Attributes[Operators.FusedActivation] = new OnnxAttribute { Name = Operators.FusedActivation, S = "Relu" };
                output = relu.Outputs[0];
                removed[at] = true;
                at = r;
            }

            fused.Outputs.Add(output);
            removed[i] = true;
            removed[a] = true;
            removed[at] = true;
            replacement[at] = fused;
        }

        var result = new List<OnnxNode>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++)
        {
            if (replacement[i] is not null)
            {
                result.Add(replacement[i]!);
            }
            else if (!removed[i])
            {
                result.Add(nodes[i]);
            }
        }

        return result;
    }

    /// <summary>
    /// <c>GatherElements(data, Expand(index, shape))</c> where the expanded index is read by nothing else becomes
    /// <c>GatherExpanded</c> (see <c>Operators.GatherExpanded</c>): when the index is broadcast along every axis after
    /// the gathered one — a row gather, as the graph models' neighbour lookups are — it copies whole rows instead of
    /// materializing an int64 index per element. Pure data movement, so the result is identical.
    /// </summary>
    private static List<OnnxNode> FuseGatherExpanded(List<OnnxNode> nodes, HashSet<string> graphOutputs)
    {
        var readers = new Dictionary<string, int>(StringComparer.Ordinal);
        var producer = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < nodes.Count; i++)
        {
            foreach (string input in nodes[i].Inputs.Where(v => v.Length > 0))
            {
                readers[input] = readers.GetValueOrDefault(input) + 1;
            }

            foreach (string o in nodes[i].Outputs)
            {
                producer[o] = i;
            }
        }

        var gone = new HashSet<int>();
        var result = new List<OnnxNode>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++)
        {
            OnnxNode g = nodes[i];
            if (g.OpType == "GatherElements" && g.Domain is "" or "ai.onnx" && g.Inputs.Count == 2
                && producer.TryGetValue(g.Inputs[1], out int e) && nodes[e] is { OpType: "Expand", Domain: "" or "ai.onnx" } expand
                && readers.GetValueOrDefault(g.Inputs[1]) == 1 && !graphOutputs.Contains(g.Inputs[1]))
            {
                var fused = new OnnxNode { Name = g.Name + "/GatherExpanded", OpType = "GatherExpanded", Domain = Operators.FusedDomain };
                fused.Inputs.AddRange([g.Inputs[0], expand.Inputs[0], expand.Inputs[1]]);
                fused.Outputs.Add(g.Outputs[0]);
                foreach (var (k, a) in g.Attributes)
                {
                    fused.Attributes[k] = a;
                }

                gone.Add(e);
                result.Add(fused);
                continue;
            }

            result.Add(g);
        }

        return gone.Count == 0 ? result : result.Where(n => !gone.Contains(nodes.IndexOf(n))).ToList();
    }

    /// <summary>Runs the graph with inputs given in <see cref="InputNames"/> order.</summary>
    public Tensor[] Run(params Tensor[] inputs)
    {
        if (inputs.Length != InputNames.Count)
        {
            throw new ArgumentException($"The graph takes {InputNames.Count} inputs, got {inputs.Length}.", nameof(inputs));
        }

        var map = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        for (int i = 0; i < inputs.Length; i++)
        {
            map[InputNames[i]] = inputs[i];
        }

        return Run(map);
    }

    /// <summary>
    /// Runs, once at load, every node whose inputs are all constants (a transposed weight, a shape
    /// computed from constants) and keeps the result as a constant — what ONNX Runtime's constant
    /// folding does, so the math decoder does not re-transpose a weight on every token.
    /// </summary>
    private void FoldConstants()
    {
        var keep = new List<OnnxNode>(_nodes.Count);
        foreach (OnnxNode node in _nodes)
        {
            Operators.Kernel? kernel = Operators.Resolve(node);
            bool foldable = kernel is not null && node.Inputs.Count > 0
                && node.Inputs.All(i => i.Length == 0 || _constants.ContainsKey(i))
                && node.Outputs.All(o => !_graph.Outputs.Any(g => g.Name == o));
            if (!foldable)
            {
                keep.Add(node);
                continue;
            }

            var args = node.Inputs.Select(i => i.Length == 0 ? null : _constants[i]).ToList();
            Tensor[] results = kernel!(node, args);
            for (int o = 0; o < node.Outputs.Count && o < results.Length; o++)
            {
                _constants[node.Outputs[o]] = Materialize(results[o]);
                _folded.Add(node.Outputs[o]);
            }
        }

        _nodes.Clear();
        _nodes.AddRange(keep);
    }

    /// <summary>A pinned copy that owns exactly its data (a pooled array may be longer).</summary>
    private static Tensor Materialize(Tensor t) => t.Type switch
    {
        ElementType.Float => Tensor.FromFloats(t.ToFloatArray() is { Length: > 0 } f ? f : [0f], t.Shape),
        ElementType.Int64 => Tensor.FromLongs(t.ToLongArray() is { Length: > 0 } l ? l : [0L], t.Shape),
        _ => Tensor.FromBools(t.Bools.ToArray() is { Length: > 0 } b ? b : [false], t.Shape),
    };

    private static Tensor ConstantValue(OnnxNode node)
    {
        if (node.Attributes.TryGetValue("value", out var a) && a.T is not null)
        {
            return a.T;
        }

        if (node.Attributes.TryGetValue("value_float", out a))
        {
            return Tensor.FromFloats([a.F]);
        }

        if (node.Attributes.TryGetValue("value_floats", out a))
        {
            return Tensor.FromFloats([.. a.Floats], a.Floats.Count);
        }

        if (node.Attributes.TryGetValue("value_int", out a))
        {
            return Tensor.FromLongs([a.I]);
        }

        if (node.Attributes.TryGetValue("value_ints", out a))
        {
            return Tensor.FromLongs([.. a.Ints], a.Ints.Count);
        }

        throw new NotSupportedException($"Constant node '{node.Name}' has no supported value attribute.");
    }
}
