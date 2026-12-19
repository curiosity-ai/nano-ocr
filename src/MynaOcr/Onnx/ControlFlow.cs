namespace MynaOcr.Onnx;

/// <summary>
/// ONNX control flow: <c>If</c> and <c>Loop</c>. Each branch (or loop body) is compiled once, at load, into a session of its own (constant
/// folding and fusion included) whose constants are the outer graph's constants the branch reads; the outer
/// values it reads that are not constant become extra inputs of the <c>If</c> node, so the outer plan keeps
/// them alive until the node runs and frees them after.
/// </summary>
internal static class ControlFlow
{
    /// <summary>The names <paramref name="graph"/> (and any subgraph inside it) reads but does not define.</summary>
    public static List<string> FreeNames(OnnxGraph graph)
    {
        var defined = new HashSet<string>(graph.Initializers.Keys, StringComparer.Ordinal);
        defined.UnionWith(graph.Inputs.Select(i => i.Name));
        foreach (OnnxNode n in graph.Nodes)
        {
            defined.UnionWith(n.Outputs);
        }

        var seen = new HashSet<string>(StringComparer.Ordinal);
        var free = new List<string>();
        void Use(string name)
        {
            if (name.Length > 0 && !defined.Contains(name) && seen.Add(name))
            {
                free.Add(name);
            }
        }

        foreach (OnnxNode n in graph.Nodes)
        {
            n.Inputs.ForEach(Use);
            foreach (OnnxAttribute a in n.Attributes.Values)
            {
                if (a.G is not null)
                {
                    FreeNames(a.G).ForEach(Use);
                }
            }
        }

        return free;
    }

    /// <summary>
    /// A copy of the <c>If</c> node <paramref name="node"/> whose inputs are the condition followed by the
    /// outer values either branch reads, with a kernel that runs the branch the condition selects.
    /// </summary>
    public static OnnxNode BindIf(OnnxNode node, Func<OnnxGraph, InferenceSession> compile)
    {
        OnnxGraph thenGraph = node.Attributes["then_branch"].G ?? throw new InvalidDataException($"If node '{node.Name}' has no then_branch.");
        OnnxGraph elseGraph = node.Attributes["else_branch"].G ?? throw new InvalidDataException($"If node '{node.Name}' has no else_branch.");
        InferenceSession thenBranch = compile(thenGraph), elseBranch = compile(elseGraph);
        var bound = new OnnxNode { Name = node.Name, OpType = node.OpType, Domain = node.Domain };
        bound.Inputs.Add(node.Inputs[0]);
        var outer = thenBranch.InputNames.Concat(elseBranch.InputNames).Distinct(StringComparer.Ordinal).ToList();
        bound.Inputs.AddRange(outer);
        bound.Outputs.AddRange(node.Outputs);
        foreach (var (k, a) in node.Attributes)
        {
            bound.Attributes[k] = a;
        }

        bound.Bound = (n, x) =>
        {
            Tensor cond = x[0]!;
            bool taken = cond.Type switch
            {
                ElementType.Bool => cond.Bools[0],
                ElementType.Int64 => cond.Longs[0] != 0,
                _ => cond.Floats[0] != 0,
            };
            InferenceSession branch = taken ? thenBranch : elseBranch;
            var feeds = new Dictionary<string, Tensor>(StringComparer.Ordinal);
            for (int i = 0; i < outer.Count; i++)
            {
                feeds[outer[i]] = x[i + 1]!;
            }

            Tensor[] results = branch.Run(feeds);

            // A branch output that is one of the outer values (or a constant) is not the branch's to give
            // away: hand out an alias, which the outer session can release like any result.
            for (int o = 0; o < results.Length; o++)
            {
                Tensor r = results[o];
                if (r.Store.Pinned || x.Any(t => ReferenceEquals(t, r)))
                {
                    results[o] = r.Reshape((int[])r.Shape.Clone());
                }
            }

            return results;
        };
        return bound;
    }

    /// <summary>
    /// A copy of the <c>Loop</c> node <paramref name="node"/> whose inputs are <c>M</c>, <c>cond</c>, the initial
    /// carried values and then the outer values the body reads, with a kernel that runs the body while the trip
    /// count and the condition allow (ONNX <c>Loop</c>, opset 16+). The body is compiled once; each step's carried
    /// outputs feed the next step and the previous step's are released, so a carried value may change shape (or
    /// rank) from one step to the next. Scan outputs are not supported (no model this library runs has any).
    /// </summary>
    public static OnnxNode BindLoop(OnnxNode node, Func<OnnxGraph, InferenceSession> compile)
    {
        OnnxGraph body = node.Attributes["body"].G ?? throw new InvalidDataException($"Loop node '{node.Name}' has no body.");
        int carried = node.Inputs.Count - 2;
        if (body.Inputs.Count != carried + 2 || body.Outputs.Count != carried + 1)
        {
            throw new NotSupportedException($"Loop node '{node.Name}': scan outputs are not supported "
                + $"({carried} carried values, body has {body.Inputs.Count} inputs and {body.Outputs.Count} outputs).");
        }

        InferenceSession step = compile(body);
        string[] bodyInputs = body.Inputs.Select(i => i.Name).ToArray();
        var outer = step.InputNames.Where(n => !bodyInputs.Contains(n, StringComparer.Ordinal)).ToList();
        var bound = new OnnxNode { Name = node.Name, OpType = node.OpType, Domain = node.Domain };
        bound.Inputs.AddRange(node.Inputs);
        bound.Inputs.AddRange(outer);
        bound.Outputs.AddRange(node.Outputs);
        foreach (var (k, a) in node.Attributes)
        {
            bound.Attributes[k] = a;
        }

        bound.Bound = (n, x) =>
        {
            long trips = x[0] is { } m ? m.ToLongArray()[0] : long.MaxValue;
            bool go = x[1] is not { } c || Truth(c);
            var feeds = new Dictionary<string, Tensor>(StringComparer.Ordinal);
            for (int i = 0; i < outer.Count; i++)
            {
                feeds[outer[i]] = x[carried + 2 + i]!;
            }

            // The loop's own values: the inputs (the caller's, never released here) until the first step has run.
            var values = new Tensor[carried];
            for (int i = 0; i < carried; i++)
            {
                values[i] = x[i + 2] ?? throw new InvalidDataException($"Loop node '{n.Name}': carried value {i} is missing.");
            }

            bool owned = false;
            Tensor cond = x[1] ?? Tensor.FromBools([true]);
            for (long it = 0; it < trips && go; it++)
            {
                feeds[bodyInputs[0]] = Tensor.FromLongs([it]);
                feeds[bodyInputs[1]] = cond;
                for (int i = 0; i < carried; i++)
                {
                    feeds[bodyInputs[i + 2]] = values[i];
                }

                Tensor[] r = step.Run(feeds);

                // A result that is one of the feeds (a pass-through) or a constant is not the body's to give away.
                for (int o = 0; o < r.Length; o++)
                {
                    if (r[o].Store.Pinned || feeds.Values.Any(t => ReferenceEquals(t, r[o])) || x.Any(t => ReferenceEquals(t, r[o])))
                    {
                        r[o] = r[o].Reshape((int[])r[o].Shape.Clone());
                    }
                }

                if (owned)
                {
                    cond.Release();
                    foreach (Tensor v in values)
                    {
                        v.Release();
                    }
                }

                cond = r[0];
                go = Truth(cond);
                for (int i = 0; i < carried; i++)
                {
                    values[i] = r[i + 1];
                }

                owned = true;
            }

            if (owned)
            {
                cond.Release();
                return values;
            }

            return values.Select(v => v.Reshape((int[])v.Shape.Clone())).ToArray();
        };
        return bound;
    }

    private static bool Truth(Tensor cond) => cond.Type switch
    {
        ElementType.Bool => cond.Bools[0],
        ElementType.Int64 => cond.Longs[0] != 0,
        _ => cond.Floats[0] != 0,
    };
}
