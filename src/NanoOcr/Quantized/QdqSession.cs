using NanoOcr.Onnx;

namespace NanoOcr.Quantized;

/// <summary>Which summation order float means follow (<see cref="QdqSession"/>).</summary>
public enum MeanOrder
{
    /// <summary>
    /// <c>ORT_ENABLE_EXTENDED</c>: <c>ReduceMean</c> over the last two axes of an NCHW tensor,
    /// Eigen's vectorized sum of each channel's row.
    /// </summary>
    Extended,

    /// <summary>
    /// <c>ORT_ENABLE_ALL</c> (ONNX Runtime's default): the NHWC transformer turns the quantized
    /// convolutions channels-last and the <c>ReduceMean</c> between them reduces axes 1 and 2, which
    /// ORT does row by row (<c>FastReduceRK</c>): each channel's values added in pixel order, then
    /// divided by the count.
    /// </summary>
    All,
}

/// <summary>
/// Runs an INT8 QDQ ONNX model (QuantizeLinear / DequantizeLinear around float operators, as
/// ONNX Runtime's quantization tools write them) the way ONNX Runtime's CPU provider does after its
/// QDQ transformations, so the integers agree with it:
/// <list type="bullet">
/// <item><c>DQ → Conv → Q</c> with int8 weights and int32 bias → <c>QLinearConv</c> (exact int32 sums, then
/// <see cref="Requant"/>).</item>
/// <item><c>DQ, DQ → Add → Q</c> → <c>QLinearAdd</c>; <c>DQ → GlobalAveragePool → Q</c> →
/// <c>QLinearGlobalAveragePool</c>.</item>
/// <item><c>DQ → element-wise unary ops → Q</c> → a 256-entry byte table (the float values a byte
/// stands for are only 256, so the table holds exactly what the float ops compute);
/// <c>MaxPool</c>, nearest <c>Resize</c> and <c>Concat</c> run on the bytes.</item>
/// <item>Everything else runs in float, as ONNX Runtime leaves it.</item>
/// </list>
/// Activations are channels-last. The model is compiled once; <see cref="Run"/> is thread-safe.
/// </summary>
public sealed class QdqSession
{
    private readonly Step[] _steps;
    private readonly int _slotCount;
    private readonly int[] _lastUse;
    private readonly bool[] _keep;
    private readonly int _inputSlot;
    private readonly int _outputSlot;
    private readonly List<(string Name, int Slot, float[] Table)> _lazyViews = [];

    /// <summary>
    /// Compiles <paramref name="model"/>. <paramref name="fuse"/> folds byte tables into the
    /// convolutions before them and computes <c>Q(Mul(x, gate))</c> and <c>Q(Concat(…))</c> straight
    /// from bytes — the same bytes; off keeps every tensor ONNX Runtime has observable.
    /// </summary>
    /// <param name="model">The QDQ model.</param>
    /// <param name="fuse">Fold table steps into the operations around them (no change to any value).</param>
    /// <param name="means">
    /// How float means over H·W are summed: ONNX Runtime's order at <c>ORT_ENABLE_EXTENDED</c> (the
    /// graph as written) or at its default <c>ORT_ENABLE_ALL</c>, where the layout pass makes the
    /// tensors channels-last (see <see cref="MeanOrder"/>).
    /// </param>
    public QdqSession(OnnxModel model, bool fuse = true, MeanOrder means = MeanOrder.Extended)
    {
        var c = new Compiler(model, fuse, means);
        c.Compile();
        List<Step> steps = c.Steps;
        if (fuse)
        {
            steps = FuseTables(steps, c.OutputSlot);
        }

        _steps = [.. steps];
        _slotCount = c.SlotCount;
        _inputSlot = c.InputSlot;
        _outputSlot = c.OutputSlot;
        _lazyViews = c.LazyViews;
        InputName = c.InputName;
        InputQuantization = c.InputQuantization;
        _lastUse = new int[_slotCount];
        Array.Fill(_lastUse, -1);
        for (int i = 0; i < _steps.Length; i++)
        {
            foreach (int s in _steps[i].Inputs)
            {
                _lastUse[s] = i;
            }
        }

        // An alias keeps its owner alive as long as itself.
        for (int i = _steps.Length - 1; i >= 0; i--)
        {
            if (_steps[i] is RelabelStep r)
            {
                int owner = r.Inputs[0];
                _lastUse[owner] = Math.Max(_lastUse[owner], _lastUse[r.Output]);
            }
        }

        _keep = new bool[_slotCount];
        _keep[_outputSlot] = true;
        if (Array.Find(_steps, s => s.Output == _outputSlot) is RelabelStep alias)
        {
            _keep[alias.Inputs[0]] = true;
        }
    }

    /// <summary>The graph input's name.</summary>
    public string InputName { get; }

    /// <summary>
    /// When the graph starts by quantizing its input, that quantization: a caller can then pass the
    /// bytes to <see cref="RunQuantized"/> and skip the float tensor.
    /// </summary>
    public (float Scale, int Zero)? InputQuantization { get; }

    /// <summary>The compiled steps (for profiles).</summary>
    internal IReadOnlyList<Step> Steps => _steps;

    /// <summary>
    /// Runs the model on a float NCHW (row-major) input. <paramref name="observer"/>, if given, sees
    /// every tensor the run computes (by ONNX name), and the float values of the
    /// <c>DequantizeLinear → unary</c> chains held as tables.
    /// </summary>
    public QValue Run(float[] input, int[] shape, Action<string, QValue>? observer = null, Action<string, string, double>? timing = null)
    {
        QValue x = QValue.Floats(shape, false);
        input.AsSpan(0, x.Length).CopyTo(x.F);
        return Execute(x, 0, observer, timing);
    }

    /// <summary>
    /// Runs the model on its input already quantized with <see cref="InputQuantization"/>:
    /// <paramref name="nhwc"/> holds <c>[N, H, W, C]</c> bytes.
    /// </summary>
    public QValue RunQuantized(byte[] nhwc, int n, int c, int h, int w, Action<string, QValue>? observer = null, Action<string, string, double>? timing = null)
    {
        if (InputQuantization is not { } q)
        {
            throw new InvalidOperationException("The model does not start by quantizing its input.");
        }

        QValue x = QValue.Bytes([n, c, h, w], true, q.Scale, q.Zero);
        nhwc.AsSpan(0, x.Length).CopyTo(x.U8);
        return Execute(x, 1, observer, timing);
    }

    private QValue Execute(QValue input, int firstStep, Action<string, QValue>? observer, Action<string, string, double>? timing)
    {
        var slots = new QValue?[_slotCount];
        slots[firstStep == 0 ? _inputSlot : _steps[0].Output] = input;
        if (firstStep == 1)
        {
            Release(slots, 0);
        }

        for (int i = firstStep; i < _steps.Length; i++)
        {
            Step s = _steps[i];
            var args = new QValue[s.Inputs.Length];
            for (int k = 0; k < args.Length; k++)
            {
                args[k] = slots[s.Inputs[k]] ?? throw new InvalidOperationException($"Slot {s.Inputs[k]} of {s.Name} is empty.");
            }

            long t0 = timing is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
            QValue o;
            try
            {
                o = s.Run(args);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                throw new InvalidOperationException($"Step {i} ({s.Kind} → {s.Name}) failed: {e.Message}", e);
            }

            timing?.Invoke(s.Kind, s.Name, System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
            if (_keep[s.Output])
            {
                o.Kept = true;
            }

            slots[s.Output] = o;
            if (observer is not null)
            {
                observer(s.Name, o);
                foreach ((string name, int slot, float[] table) in _lazyViews)
                {
                    if (slot == s.Output)
                    {
                        QValue v = QValue.Floats(o.Shape, o.ChannelsLast);
                        for (int e = 0; e < o.Length; e++)
                        {
                            v.F![e] = table[o.U8![e]];
                        }

                        observer(name, v);
                        v.Release();
                    }
                }
            }

            Release(slots, i);
        }

        return slots[_outputSlot]!;
    }

    private void Release(QValue?[] slots, int step)
    {
        foreach (int s in _steps[step].Inputs)
        {
            if (_lastUse[s] == step && !_keep[s] && slots[s] is { } v)
            {
                v.Release();
                slots[s] = null;
            }
        }
    }

    /// <summary>Folds a byte table into the convolution producing its only input.</summary>
    private static List<Step> FuseTables(List<Step> steps, int outputSlot)
    {
        var uses = new Dictionary<int, int>();
        foreach (Step s in steps)
        {
            foreach (int i in s.Inputs)
            {
                uses[i] = uses.GetValueOrDefault(i) + 1;
            }
        }

        var producer = new Dictionary<int, int>();
        for (int i = 0; i < steps.Count; i++)
        {
            producer[steps[i].Output] = i;
        }

        var result = new List<Step>(steps);
        for (int i = 0; i < result.Count; i++)
        {
            if (result[i] is LutStep lut && uses.GetValueOrDefault(lut.Inputs[0]) == 1 && lut.Inputs[0] != outputSlot
                && producer.TryGetValue(lut.Inputs[0], out int pi) && result[pi] is QConvStep conv && conv.FusedTable is null)
            {
                result[pi] = conv.WithTable(lut);
                result[i] = null!;
            }
        }

        return result.Where(s => s is not null).ToList();
    }

    // ─────────────────────────────── the compiler ───────────────────────────────

    private abstract class Sym;

    /// <summary>A constant; <see cref="Raw"/> etc. when it is <c>DequantizeLinear</c> of quantized data.</summary>
    private sealed class SConst(Tensor t) : Sym
    {
        public Tensor T = t;
        public long[]? Raw;
        public float[]? Scales;
        public long[]? Zeros;
        public int DataType;
    }

    /// <summary>A runtime tensor (bytes with scale/zero, or floats).</summary>
    private sealed class SRun(int slot, bool bytes, float scale = 0, int zero = 0) : Sym
    {
        public readonly int Slot = slot;
        public readonly bool Bytes = bytes;
        public readonly float Scale = scale;
        public readonly int Zero = zero;
    }

    /// <summary>The float tensor <c>Table[bytes]</c> of a runtime byte tensor, not computed until needed.</summary>
    private sealed class SLazy(int slot, float[] table, bool affine, float scale, int zero) : Sym
    {
        public readonly int Slot = slot;
        public readonly float[] Table = table;
        public readonly bool Affine = affine;
        public readonly float Scale = scale;
        public readonly int Zero = zero;
        public int Materialized = -1;
    }

    private sealed class Compiler(OnnxModel model, bool fuse, MeanOrder means)
    {
        private readonly OnnxGraph _g = model.Graph;
        private readonly Dictionary<string, Sym> _syms = new(StringComparer.Ordinal);
        private readonly Dictionary<string, List<OnnxNode>> _consumers = new(StringComparer.Ordinal);
        private readonly HashSet<string> _graphOutputs = new(StringComparer.Ordinal);
        private readonly HashSet<OnnxNode> _done = [];

        public readonly List<Step> Steps = [];
        public readonly List<(string, int, float[])> LazyViews = [];
        public int SlotCount;
        public int InputSlot;
        public int OutputSlot;
        public string InputName = "";
        public (float, int)? InputQuantization;

        public void Compile()
        {
            foreach ((string name, Tensor t) in _g.Initializers)
            {
                _syms[name] = new SConst(t) { DataType = t.SourceDataType };
            }

            if (_g.Inputs.Count != 1 || _g.Outputs.Count != 1)
            {
                throw new NotSupportedException("Quantized models with one input and one output are supported.");
            }

            InputName = _g.Inputs[0].Name;
            InputSlot = SlotCount++;
            _syms[InputName] = new SRun(InputSlot, false);
            _graphOutputs.Add(_g.Outputs[0].Name);
            foreach (OnnxNode n in _g.Nodes)
            {
                foreach (string i in n.Inputs)
                {
                    if (i.Length > 0)
                    {
                        (_consumers.TryGetValue(i, out var l) ? l : _consumers[i] = []).Add(n);
                    }
                }
            }

            foreach (OnnxNode n in _g.Nodes)
            {
                if (!_done.Contains(n))
                {
                    Node(n);
                }
            }

            Sym outSym = _syms[_g.Outputs[0].Name];
            OutputSlot = outSym switch
            {
                SRun r => r.Slot,
                SLazy l => Materialize(l, _g.Outputs[0].Name),
                _ => throw new NotSupportedException("A constant graph output is not supported."),
            };
        }

        private int Emit(Step s, string name, params int[] inputs)
        {
            s.Inputs = inputs;
            s.Output = SlotCount++;
            s.Name = name;
            Steps.Add(s);
            return s.Output;
        }

        private Sym In(OnnxNode n, int i) => i < n.Inputs.Count && n.Inputs[i].Length > 0
            ? _syms.TryGetValue(n.Inputs[i], out Sym? s) ? s : throw new NotSupportedException($"{n}: input {n.Inputs[i]} is unknown.")
            : null!;

        /// <summary>The <c>QuantizeLinear</c> that alone consumes <paramref name="name"/>, if any.</summary>
        private OnnxNode? OnlyQuantize(string name) =>
            !_graphOutputs.Contains(name) && _consumers.TryGetValue(name, out var l) && l.Count == 1 && l[0].OpType == "QuantizeLinear"
                ? l[0] : null;

        private (float Scale, int Zero) QParams(OnnxNode q)
        {
            var s = (SConst)In(q, 1);
            int zero = q.Inputs.Count > 2 && q.Inputs[2].Length > 0 ? (int)((SConst)In(q, 2)).T.Longs[0] : 0;
            if (q.Inputs.Count > 2 && ((SConst)In(q, 2)).DataType is not (0 or 2))
            {
                throw new NotSupportedException($"{q}: only uint8 activations are supported.");
            }

            return (s.T.Floats[0], zero);
        }

        private int Materialize(SLazy l, string name)
        {
            if (l.Materialized < 0)
            {
                l.Materialized = Emit(new LutFloatStep(l.Table), name, l.Slot);
            }

            return l.Materialized;
        }

        /// <summary>The float slot of a runtime value.</summary>
        private int FloatSlot(Sym s, string name) => s switch
        {
            SRun { Bytes: false } r => r.Slot,
            SLazy l => Materialize(l, name),
            SRun r => Emit(new LutFloatStep(Dq(r.Scale, r.Zero)), name, r.Slot),
            _ => throw new NotSupportedException($"{name}: a constant where a tensor is expected."),
        };

        private static float[] Dq(float scale, int zero)
        {
            var t = new float[256];
            for (int i = 0; i < 256; i++)
            {
                t[i] = (i - zero) * scale;
            }

            return t;
        }

        private static byte[] QTable(float[] table, float scale, int zero)
        {
            var t = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                t[i] = Requant.Quantize(table[i], scale, zero);
            }

            return t;
        }

        private static bool IsIdentity(byte[] t)
        {
            for (int i = 0; i < 256; i++)
            {
                if (t[i] != i)
                {
                    return false;
                }
            }

            return true;
        }

        private void Node(OnnxNode n)
        {
            string o = n.Outputs[0];
            switch (n.OpType)
            {
                case "Constant":
                    _syms[o] = new SConst(n.Attributes["value"].T!) { DataType = n.Attributes["value"].T!.SourceDataType };
                    return;
                case "QuantizeLinear":
                    Quantize(n);
                    return;
                case "DequantizeLinear":
                    Dequantize(n);
                    return;
                case "Relu":
                    Unary(n, FUnary.Relu, 0, 0);
                    return;
                case "Sigmoid":
                    Unary(n, FUnary.Sigmoid, 0, 0);
                    return;
                case "HardSigmoid":
                    Unary(n, FUnary.HardSigmoid, n.Float("alpha", 0.2f), n.Float("beta", 0.5f));
                    return;
                case "Gelu":
                    if (n.Str("approximate", "none") != "tanh")
                    {
                        throw new NotSupportedException($"{n}: only approximate='tanh' Gelu is supported.");
                    }

                    Unary(n, FUnary.GeluTanh, 0, 0);
                    return;
                case "Conv":
                    Conv(n);
                    return;
                case "Add":
                case "Mul":
                    Binary(n);
                    return;
                case "GlobalAveragePool":
                    Pool(n, true, true);
                    return;
                case "ReduceMean":
                    {
                        long[] axes = n.Inputs.Count > 1 ? [.. ((SConst)In(n, 1)).T.Longs] : n.Ints("axes") ?? [];
                        bool keep = n.Int("keepdims", 1) != 0;
                        if (axes.SequenceEqual([2L, 3L]))
                        {
                            Pool(n, true, keep);
                        }
                        else if (axes.SequenceEqual([2L]))
                        {
                            Pool(n, false, keep);
                        }
                        else
                        {
                            throw new NotSupportedException($"{n}: ReduceMean over {string.Join(',', axes)}.");
                        }

                        return;
                    }

                case "MaxPool":
                    MaxPool(n);
                    return;
                case "Resize":
                    Resize(n);
                    return;
                case "Concat":
                    Concat(n);
                    return;
                case "ConvTranspose":
                    ConvTranspose(n);
                    return;
                case "MatMul":
                    {
                        var w = (SConst)In(n, 1);
                        _syms[o] = new SRun(Emit(new FMatMulStep(w.T.Floats.ToArray(), w.T.Shape[0], w.T.Shape[1]), o, FloatSlot(In(n, 0), n.Inputs[0])), false);
                        return;
                    }

                case "Softmax":
                    _syms[o] = new SRun(Emit(new FSoftmaxStep(), o, FloatSlot(In(n, 0), n.Inputs[0])), false);
                    return;
                case "Transpose":
                    if (n.Ints("perm") is not [0, 2, 1])
                    {
                        throw new NotSupportedException($"{n}: only perm [0,2,1] of a channels-last NCL tensor is supported.");
                    }

                    _syms[o] = new SRun(Emit(new RelabelStep(), o, FloatSlot(In(n, 0), n.Inputs[0])), false);
                    return;
                default:
                    throw new NotSupportedException($"{n}: operator {n.OpType} is not supported by the quantized runtime.");
            }
        }

        private void Quantize(OnnxNode n)
        {
            (float s, int z) = QParams(n);
            string o = n.Outputs[0];
            switch (In(n, 0))
            {
                case SLazy l:
                    {
                        byte[] t = QTable(l.Table, s, z);
                        _syms[o] = l.Affine && l.Scale == s && l.Zero == z && IsIdentity(t)
                            ? new SRun(l.Slot, true, s, z)
                            : new SRun(Emit(new LutStep(t, s, z), o, l.Slot), true, s, z);
                        return;
                    }

                case SRun { Bytes: false } r:
                    if (r.Slot == InputSlot && Steps.Count == 0)
                    {
                        InputQuantization = (s, z);
                    }

                    _syms[o] = new SRun(Emit(new QuantizeStep(s, z), o, r.Slot), true, s, z);
                    return;
                default:
                    throw new NotSupportedException($"{n}: unsupported input.");
            }
        }

        private void Dequantize(OnnxNode n)
        {
            string o = n.Outputs[0];
            Sym x = In(n, 0);
            if (x is SConst c)
            {
                var s = (SConst)In(n, 1);
                SConst? zc = n.Inputs.Count > 2 && n.Inputs[2].Length > 0 ? (SConst)In(n, 2) : null;
                int axis = (int)n.Int("axis", 1);
                int[] shape = c.T.Shape;
                if (axis < 0)
                {
                    axis += Math.Max(1, shape.Length);
                }

                int inner = 1;
                for (int i = axis + 1; i < shape.Length; i++)
                {
                    inner *= shape[i];
                }

                long[] raw = [.. c.T.Longs];
                float[] scales = [.. s.T.Floats];
                long[] zeros = zc is null ? new long[scales.Length] : [.. zc.T.Longs];
                var f = new float[raw.Length];
                for (int i = 0; i < raw.Length; i++)
                {
                    int ch = scales.Length == 1 ? 0 : i / inner % scales.Length;
                    f[i] = (raw[i] - zeros[ch]) * scales[ch];
                }

                _syms[o] = new SConst(Tensor.FromFloats(f, shape)) { Raw = raw, Scales = scales, Zeros = zeros, DataType = c.DataType };
                return;
            }

            if (x is SRun { Bytes: true } r)
            {
                (float scale, int zero) = QParams(n);
                var l = new SLazy(r.Slot, Dq(scale, zero), true, scale, zero);
                _syms[o] = l;
                LazyViews.Add((o, r.Slot, l.Table));
                return;
            }

            throw new NotSupportedException($"{n}: DequantizeLinear of a float tensor.");
        }

        private void Unary(OnnxNode n, FUnary op, float alpha, float beta)
        {
            string o = n.Outputs[0];
            switch (In(n, 0))
            {
                case SLazy l:
                    {
                        var t = new float[256];
                        for (int i = 0; i < 256; i++)
                        {
                            t[i] = FloatOps.Apply(op, l.Table[i], alpha, beta);
                        }

                        var nl = new SLazy(l.Slot, t, false, 0, 0);
                        _syms[o] = nl;
                        LazyViews.Add((o, l.Slot, t));
                        return;
                    }

                case SRun { Bytes: false } r:
                    _syms[o] = new SRun(Emit(new FUnaryStep(op, alpha, beta), o, r.Slot), false);
                    return;
                default:
                    throw new NotSupportedException($"{n}: unsupported input.");
            }
        }

        private static ConvGeometry Geometry(OnnxNode n, int[] wshape)
        {
            bool oneD = wshape.Length == 3;
            int kh = oneD ? 1 : wshape[2], kw = oneD ? wshape[2] : wshape[3];
            long[] st = n.Ints("strides") ?? (oneD ? [1] : [1, 1]);
            long[] pads = n.Ints("pads") ?? (oneD ? [0, 0] : [0, 0, 0, 0]);
            string auto = n.Str("auto_pad", "NOTSET");
            if (auto is not ("NOTSET" or "SAME_UPPER" or "VALID"))
            {
                throw new NotSupportedException($"{n}: auto_pad {auto}.");
            }

            long[] dil = n.Ints("dilations") ?? [];
            if (dil.Any(d => d != 1))
            {
                throw new NotSupportedException($"{n}: dilations.");
            }

            return oneD
                ? new ConvGeometry(1, kw, 1, (int)st[0], 0, (int)pads[0], 0, (int)pads[1], auto == "SAME_UPPER")
                : new ConvGeometry(kh, kw, (int)st[0], (int)st[1], (int)pads[0], (int)pads[1], (int)pads[2], (int)pads[3], auto == "SAME_UPPER");
        }

        private void Conv(OnnxNode n)
        {
            string o = n.Outputs[0];
            Sym x = In(n, 0);
            var w = (SConst)In(n, 1);
            var b = n.Inputs.Count > 2 && n.Inputs[2].Length > 0 ? (SConst)In(n, 2) : null;
            int[] ws = w.T.Shape;
            int cout = ws[0], cinPerGroup = ws[1];
            int group = (int)n.Int("group", 1);
            bool depthwise = group > 1;
            if (depthwise && cinPerGroup != 1)
            {
                throw new NotSupportedException($"{n}: grouped (not depthwise) convolution.");
            }

            ConvGeometry g = Geometry(n, ws);
            OnnxNode? q = OnlyQuantize(o);
            if (x is SLazy { Affine: true } l && w.Raw is not null && w.DataType == 3 && w.Zeros!.All(z => z == 0)
                && (b is null || (b.Raw is not null && b.DataType == 6)) && q is not null)
            {
                (float sy, int zy) = QParams(q);
                PackedQConv packed = Int8Kernels.Pack(w.Raw, cout, depthwise ? 1 : cinPerGroup, g.Kh, g.Kw, depthwise, b?.Raw, l.Scale, l.Zero, ExpandScales(w.Scales!, cout), sy, zy);
                string qo = q.Outputs[0];
                _syms[qo] = new SRun(Emit(new QConvStep(packed, g, depthwise, sy, null, 0, 0), qo, l.Slot), true, sy, zy);
                _done.Add(q);
                return;
            }

            float[]? bias = b is null ? null : [.. b.T.Floats];
            _syms[o] = new SRun(Emit(new FConvStep([.. w.T.Floats], bias, cout, cinPerGroup, g, depthwise), o, FloatSlot(x, n.Inputs[0])), false);
        }

        private static float[] ExpandScales(float[] s, int n) => s.Length == n ? s : Enumerable.Repeat(s[0], n).ToArray();

        private void Binary(OnnxNode n)
        {
            string o = n.Outputs[0];
            bool mul = n.OpType == "Mul";
            Sym a = In(n, 0), b = In(n, 1);
            if (a is SConst && b is not SConst)
            {
                (a, b) = (b, a);
            }

            OnnxNode? q = OnlyQuantize(o);
            if (!mul && q is not null && a is SLazy { Affine: true } la && b is SLazy { Affine: true } lb)
            {
                (float sc, int zc) = QParams(q);
                string qo = q.Outputs[0];
                _syms[qo] = new SRun(Emit(new QAddStep(la.Scale, la.Zero, lb.Scale, lb.Zero, sc, zc), qo, la.Slot, lb.Slot), true, sc, zc);
                _done.Add(q);
                return;
            }

            if (fuse && mul && q is not null && (a is SLazy || b is SLazy) && a is not SConst && b is not SConst)
            {
                // Q(Mul(x, gate)): the byte tensor stays bytes; the gate is materialized (small).
                SLazy big = a as SLazy ?? (SLazy)b;
                Sym gate = ReferenceEquals(big, a) ? b : a;
                (float sc, int zc) = QParams(q);
                string qo = q.Outputs[0];
                int gateSlot = FloatSlot(gate, ReferenceEquals(gate, a) ? n.Inputs[0] : n.Inputs[1]);
                _syms[qo] = new SRun(Emit(new QMulGateStep(big.Table, sc, zc), qo, big.Slot, gateSlot), true, sc, zc);
                _done.Add(q);
                return;
            }

            if (fuse && !mul && a is not SConst && b is not SConst && (a is SLazy { Materialized: < 0 } || b is SLazy { Materialized: < 0 }))
            {
                // Add(DQ(x), DQ(y)) read straight from the bytes: tA[x] + tB[y] in one pass, the same
                // float addition as materializing both and adding.
                float[]? ta = a is SLazy { Materialized: < 0 } xa ? xa.Table : null;
                float[]? tb = b is SLazy { Materialized: < 0 } xb ? xb.Table : null;
                int ia = ta is not null ? ((SLazy)a).Slot : FloatSlot(a, n.Inputs[0]);
                int ib = tb is not null ? ((SLazy)b).Slot : FloatSlot(b, n.Inputs[1]);
                _syms[o] = new SRun(Emit(new FLutAddStep(ta, tb), o, ia, ib), false);
                return;
            }

            int sa = FloatSlot(a, n.Inputs[0]);
            if (b is SConst c)
            {
                _syms[o] = new SRun(Emit(new FBinaryStep(mul, [.. c.T.Floats]), o, sa), false);
                return;
            }

            _syms[o] = new SRun(Emit(new FBinaryStep(mul, null), o, sa, FloatSlot(b, n.Inputs[1])), false);
        }

        private void Pool(OnnxNode n, bool overWidth, bool keep)
        {
            string o = n.Outputs[0];
            Sym x = In(n, 0);
            OnnxNode? q = n.OpType == "GlobalAveragePool" ? OnlyQuantize(o) : null;
            if (q is not null && x is SLazy { Affine: true } l)
            {
                (float sy, int zy) = QParams(q);
                string qo = q.Outputs[0];
                _syms[qo] = new SRun(Emit(new QGapStep(sy, zy), qo, l.Slot), true, sy, zy);
                _done.Add(q);
                return;
            }

            _syms[o] = new SRun(Emit(new FMeanStep(overWidth, keep, overWidth && means == MeanOrder.All), o, FloatSlot(x, n.Inputs[0])), false);
        }

        private void MaxPool(OnnxNode n)
        {
            string o = n.Outputs[0];
            long[] k = n.Ints("kernel_shape")!;
            if (n.Int("ceil_mode", 0) != 0)
            {
                throw new NotSupportedException($"{n}: ceil_mode.");
            }

            long[] st = n.Ints("strides") ?? [1, 1];
            long[] pads = n.Ints("pads") ?? [0, 0, 0, 0];
            var g = new ConvGeometry((int)k[0], (int)k[1], (int)st[0], (int)st[1], (int)pads[0], (int)pads[1], (int)pads[2], (int)pads[3], n.Str("auto_pad", "NOTSET") == "SAME_UPPER");
            if (In(n, 0) is SLazy l && Enumerable.Range(1, 255).All(i => l.Table[i] >= l.Table[i - 1]))
            {
                int slot = Emit(new MaxPoolU8Step(g), o, l.Slot);
                var nl = new SLazy(slot, l.Table, l.Affine, l.Scale, l.Zero);
                _syms[o] = nl;
                LazyViews.Add((o, slot, l.Table));
                return;
            }

            throw new NotSupportedException($"{n}: MaxPool of a float tensor.");
        }

        private void Resize(OnnxNode n)
        {
            string o = n.Outputs[0];
            if (n.Str("mode", "nearest") != "nearest" || n.Str("coordinate_transformation_mode", "half_pixel") != "asymmetric"
                || n.Str("nearest_mode", "round_prefer_floor") != "floor")
            {
                throw new NotSupportedException($"{n}: only nearest/asymmetric/floor resizes are supported.");
            }

            float[] scales = [.. ((SConst)In(n, 2)).T.Floats];
            var step = new ResizeNearestStep(scales[2], scales[3]);
            switch (In(n, 0))
            {
                case SLazy l:
                    {
                        int slot = Emit(step, o, l.Slot);
                        _syms[o] = new SLazy(slot, l.Table, l.Affine, l.Scale, l.Zero);
                        LazyViews.Add((o, slot, l.Table));
                        return;
                    }

                case var x:
                    _syms[o] = new SRun(Emit(step, o, FloatSlot(x, n.Inputs[0])), false);
                    return;
            }
        }

        private void Concat(OnnxNode n)
        {
            string o = n.Outputs[0];
            if (n.Int("axis", 0) != 1)
            {
                throw new NotSupportedException($"{n}: concatenation along axis {n.Int("axis", 0)}.");
            }

            Sym[] xs = [.. Enumerable.Range(0, n.Inputs.Count).Select(i => In(n, i))];
            OnnxNode? q = OnlyQuantize(o);
            if (fuse && q is not null && xs.All(x => x is SLazy))
            {
                (float s, int z) = QParams(q);
                byte[]?[] tables = [.. xs.Cast<SLazy>().Select(l => { byte[] t = QTable(l.Table, s, z); return IsIdentity(t) ? null : t; })];
                string qo = q.Outputs[0];
                _syms[qo] = new SRun(Emit(new QConcatStep(tables, s, z), qo, [.. xs.Cast<SLazy>().Select(l => l.Slot)]), true, s, z);
                _done.Add(q);
                return;
            }

            _syms[o] = new SRun(Emit(new FConcatStep(), o, [.. xs.Select((x, i) => FloatSlot(x, n.Inputs[i]))]), false);
        }

        private void ConvTranspose(OnnxNode n)
        {
            string o = n.Outputs[0];
            var w = (SConst)In(n, 1);
            long[] k = n.Ints("kernel_shape")!;
            long[] st = n.Ints("strides")!;
            long[] pads = n.Ints("pads") ?? [0, 0, 0, 0];
            if (k[0] != k[1] || st[0] != k[0] || st[1] != k[1] || pads.Any(p => p != 0) || n.Int("group", 1) != 1 || n.Inputs.Count > 2)
            {
                throw new NotSupportedException($"{n}: only kernel = stride, unpadded, ungrouped, bias-free ConvTranspose is supported.");
            }

            // ConvTranspose → Add(per-channel constant) [→ Relu | Sigmoid], as ONNX Runtime fuses it:
            // the same additions and activations, applied while the output is written.
            int cout = w.T.Shape[1];
            float[]? bias = null;
            FUnary? act = null;
            string final = o;
            if (fuse && OnlyConsumer(o) is { OpType: "Add" } add && In(add, add.Inputs[0] == o ? 1 : 0) is SConst bc && bc.T.Floats.Length == cout)
            {
                bias = [.. bc.T.Floats];
                _done.Add(add);
                final = add.Outputs[0];
                if (OnlyConsumer(final) is { OpType: "Relu" or "Sigmoid" } u)
                {
                    act = u.OpType == "Relu" ? FUnary.Relu : FUnary.Sigmoid;
                    _done.Add(u);
                    final = u.Outputs[0];
                }
            }

            _syms[final] = new SRun(Emit(new FConvTransposeStep([.. w.T.Floats], w.T.Shape[0], cout, (int)k[0], bias, act), final, FloatSlot(In(n, 0), n.Inputs[0])), false);
        }

        /// <summary>The one node that consumes <paramref name="name"/>, if it is not a graph output.</summary>
        private OnnxNode? OnlyConsumer(string name) =>
            !_graphOutputs.Contains(name) && _consumers.TryGetValue(name, out var l) && l.Count == 1 ? l[0] : null;
    }
}
