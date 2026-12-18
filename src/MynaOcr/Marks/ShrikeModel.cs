using System.Text.Json;

namespace MynaOcr;

/// <summary>
/// Port of <c>shrike/model.py: Model</c>: two small gradient-boosted tree ensembles (strikeout, underline) evaluated in
/// plain code. <see cref="Predict"/> gives (strike, underline) per word; words with no candidate rule in a slot (feature
/// <c>*_present == 0</c>) are never marked in that slot. The module's class <c>Model</c> is this type (a bare
/// <c>Model</c> would be too generic a name in the <c>MynaOcr</c> namespace).
/// </summary>
public sealed partial class ShrikeModel
{
    /// <summary>A tree node: a split, or a leaf when <see cref="Left"/> is null.</summary>
    internal sealed class Node
    {
        public int Feature;
        public double Threshold;
        public bool LessOrEqual = true;
        public bool DefaultLeft = true;
        public Node? Left, Right;
        public double Leaf;
    }

    /// <summary>Port of <c>model.Ensemble</c>: trees and a probability threshold.</summary>
    public sealed class Ensemble
    {
        private readonly Node[] trees;

        internal Ensemble(Node[] trees, double threshold)
        {
            this.trees = trees;
            Threshold = threshold;
        }

        public double Threshold { get; }

        /// <summary>
        /// <c>Ensemble.prob(x)</c>: <c>1 / (1 + exp(-sum(tree(x))))</c>. The sum is CPython's built-in <c>sum()</c> over
        /// floats, which (since 3.12) is Neumaier's compensated summation, reproduced here.
        /// </summary>
        public double Prob(ReadOnlySpan<double> x)
        {
            double s = 0.0, c = 0.0;
            for (int i = 0; i < trees.Length; i++)
            {
                double v = Tree(trees[i], x);
                if (i == 0)
                {
                    s = 0 + v;   // the int start 0 meets the first float: a plain add
                    continue;
                }

                double t = s + v;
                if (Math.Abs(s) >= Math.Abs(v)) c += (s - t) + v;
                else c += (v - t) + s;
                s = t;
            }

            if (c != 0 && double.IsFinite(c)) s += c;
            return 1.0 / (1.0 + Math.Exp(-s));
        }
    }

    /// <summary><c>model._tree</c>.</summary>
    private static double Tree(Node node, ReadOnlySpan<double> x)
    {
        while (node.Left is not null)
        {
            double v = x[node.Feature];
            bool goLeft = node.LessOrEqual ? v <= node.Threshold : v < node.Threshold;
            if (double.IsNaN(v)) goLeft = node.DefaultLeft;
            node = goLeft ? node.Left : node.Right!;
        }

        return node.Leaf;
    }

    private static readonly int SPresent = Array.IndexOf(ShrikeFeatures.Names, "s_present");
    private static readonly int UPresent = Array.IndexOf(ShrikeFeatures.Names, "u_present");

    private ShrikeModel(Ensemble strike, Ensemble under)
    {
        Strike = strike;
        Under = under;
    }

    public Ensemble Strike { get; }
    public Ensemble Under { get; }

    /// <summary><c>Model.load(path)</c> (shrike.json). Throws when the feature list differs from <see cref="ShrikeFeatures.Names"/>.</summary>
    public static ShrikeModel Load(string path)
    {
        using JsonDocument d = JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { MaxDepth = 1024 });
        JsonElement root = d.RootElement;
        string[] feats = [.. root.GetProperty("features").EnumerateArray().Select(f => f.GetString()!)];
        if (!feats.SequenceEqual(ShrikeFeatures.Names))
            throw new InvalidDataException("feature list changed since this model was trained");
        return new ShrikeModel(LoadEnsemble(root.GetProperty("strike")), LoadEnsemble(root.GetProperty("under")));
    }

    private static Ensemble LoadEnsemble(JsonElement e) =>
        new([.. e.GetProperty("trees").EnumerateArray().Select(LoadNode)], e.GetProperty("threshold").GetDouble());

    private static Node LoadNode(JsonElement n)
    {
        if (n.TryGetProperty("leaf_value", out JsonElement leaf)) return new Node { Leaf = leaf.GetDouble() };
        return new Node
        {
            Feature = n.GetProperty("split_feature").GetInt32(),
            Threshold = n.GetProperty("threshold").GetDouble(),
            LessOrEqual = !n.TryGetProperty("decision_type", out JsonElement dt) || dt.GetString() == "<=",
            DefaultLeft = !n.TryGetProperty("default_left", out JsonElement dl) || dl.GetBoolean(),
            Left = LoadNode(n.GetProperty("left_child")),
            Right = LoadNode(n.GetProperty("right_child")),
        };
    }

    /// <summary><c>Model.predict(X)</c>: (strike, underline) per feature vector.</summary>
    public List<(bool Strike, bool Under)> Predict(IReadOnlyList<double[]> X)
    {
        var @out = new List<(bool, bool)>(X.Count);
        foreach (double[] x in X)
        {
            bool s = x[SPresent] > 0 && Strike.Prob(x) >= Strike.Threshold;
            bool u = x[UPresent] > 0 && Under.Prob(x) >= Under.Threshold;
            @out.Add((s, u));
        }

        return @out;
    }
}
