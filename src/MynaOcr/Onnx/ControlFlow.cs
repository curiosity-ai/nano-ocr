namespace MynaOcr.Onnx;

/// <summary>
/// ONNX control flow: <c>If</c>. Each branch is compiled once, at load, into a session of its own (constant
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
}
