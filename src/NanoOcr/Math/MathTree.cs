using System.Text;
using System.Text.Json;
using NanoOcr.Core;

namespace NanoOcr;

/// <summary>
/// Port of <c>mathtree.py</c>: symbol layout trees -> LaTeX. Per node: rel (<see cref="Rel"/>), parent node (-1 none),
/// sym (a character, <see cref="FracSym"/> for a fraction bar, an accent character for an accent), var (0 normal,
/// 1 \mathbb, 2 \mathcal, 3 \mathfrak). A formula is the tree under a START node.
/// <para>Python keeps the symbol commands (<c>CMD</c>) in a module global that <c>load_cmds</c> overwrites; here they
/// are passed in (<see cref="LoadCmds"/> reads <c>math_cmds.json</c> from the model folder).</para>
/// </summary>
public static class MathTree
{
    /// <summary><c>mathtree.REL</c>.</summary>
    public static readonly string[] Rel = ["TEXT", "START", "NEXT", "SUP", "SUB", "NUM", "DEN", "IN", "IDX", "ACC", "PIECE"];

    // mathtree.R
    public const int TEXT = 0, START = 1, NEXT = 2, SUP = 3, SUB = 4, NUM = 5, DEN = 6, IN = 7, IDX = 8, ACC = 9, PIECE = 10;

    public const string FracSym = "<frac>", Radical = "√";

    private static readonly Dictionary<string, string> Special = new()
    {
        ["{"] = @"\{", ["}"] = @"\}", ["#"] = @"\#", ["%"] = @"\%", ["&"] = @"\&", ["_"] = @"\_", ["$"] = @"\$",
        ["∖"] = @"\setminus", ["\\"] = @"\backslash", ["'"] = @"\prime", ["⋯"] = @"\cdots", ["…"] = @"\ldots",
    };

    private static readonly Dictionary<string, string> AccCmd = new()
    {
        ["^"] = @"\hat", ["~"] = @"\tilde", ["¯"] = @"\bar", ["‾"] = @"\overline", ["˙"] = @"\dot", ["¨"] = @"\ddot",
        ["ˇ"] = @"\check", ["˘"] = @"\breve", ["´"] = @"\acute", ["`"] = @"\grave", ["→"] = @"\vec", ["˚"] = @"\mathring",
    };

    private static readonly string[] VarCmd = ["", @"\mathbb", @"\mathcal", @"\mathfrak"];

    /// <summary><c>mathtree.load_cmds(path)</c>: character -> the shortest KaTeX command rendering it.</summary>
    public static Dictionary<string, string> LoadCmds(string path)
    {
        var d = new Dictionary<string, string>(StringComparer.Ordinal);
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        foreach (JsonProperty p in doc.RootElement.EnumerateObject())
            d[p.Name] = p.Value.GetString()!;
        return d;
    }

    /// <summary><c>mathtree.latex_sym</c>.</summary>
    public static string LatexSym(string ch, int var, IReadOnlyDictionary<string, string> cmd)
    {
        string s;
        if (Special.TryGetValue(ch, out string? sp)) s = sp;
        else if (PyUnicode.IsAscii(ch)) s = ch;
        else s = cmd.TryGetValue(ch, out string? c) ? c : ch;
        if (var != 0 && PyUnicode.IsAscii(s) && PyUnicode.IsAlpha(s) && s.Length == 1)
            return VarCmd[var] + "{" + s + "}";
        return s;
    }

    /// <summary><c>mathtree._join</c>: concatenate, with a space where a command name would run into a letter.</summary>
    internal static string Join(List<string> parts)
    {
        var sb = new StringBuilder();
        foreach (string s in parts)
        {
            if (sb.Length > 0 && FirstIsAlpha(s))
            {
                string o = sb.ToString();
                int k = o.LastIndexOf('\\');
                if (k >= 0 && PyUnicode.IsAlpha(o[(k + 1)..])) sb.Append(' ');
            }

            sb.Append(s);
        }

        return sb.ToString();
    }

    /// <summary><c>s[:1].isalpha()</c>.</summary>
    private static bool FirstIsAlpha(string s) =>
        s.Length > 0 && Rune.DecodeFromUtf16(s, out Rune r, out _) == System.Buffers.OperationStatus.Done && PyUnicode.IsAlpha(r.Value);

    /// <summary><c>mathtree.decode</c>: formulas as LaTeX from per-node labels, [(START node, latex)] in node order.</summary>
    public static List<(int Start, string Latex)> Decode(int nNodes, IReadOnlyList<int> rel, IReadOnlyList<int> parent,
        IReadOnlyList<string> sym, IReadOnlyList<int> var, IReadOnlyList<double> x0, IReadOnlyDictionary<string, string> cmd)
    {
        var kids = new Dictionary<(int, int), List<int>>();
        for (int n = 0; n < nNodes; n++)
        {
            if (rel[n] != TEXT && rel[n] != START && rel[n] >= 0 && parent[n] >= 0)
            {
                var key = (parent[n], rel[n]);
                if (!kids.TryGetValue(key, out var l)) kids[key] = l = [];
                l.Add(n);
            }
        }

        foreach (var key in kids.Keys.ToList())
            kids[key] = [.. kids[key].OrderBy(n => x0[n])];   // stable, as list.sort
        var seen = new HashSet<int>();

        int? FirstOf(int n, int r) => kids.TryGetValue((n, r), out var v) && v.Count > 0 ? v[0] : null;

        string RowFrom(int? first, int depth)
        {
            var parts = new List<string>();
            var queue = new List<int>();
            if (first is int f) queue.Add(f);
            while (queue.Count > 0)
            {
                int n = queue[0];
                queue.RemoveAt(0);
                if (seen.Contains(n) || depth > 60) continue;
                seen.Add(n);
                parts.Add(Item(n, depth));
                if (kids.TryGetValue((n, NEXT), out var nx)) queue.InsertRange(0, nx);
            }

            return Join(parts);
        }

        string Item(int n, int depth)
        {
            string s = sym[n];
            string core;
            if (s == FracSym)
            {
                core = @"\frac{" + RowFrom(FirstOf(n, NUM), depth + 1) + "}{" + RowFrom(FirstOf(n, DEN), depth + 1) + "}";
            }
            else if (s == Radical && (FirstOf(n, IN) is not null || FirstOf(n, IDX) is not null))
            {
                int? idx = FirstOf(n, IDX);
                // Python evaluates the body first, then the index
                string body = RowFrom(FirstOf(n, IN), depth + 1);
                core = idx is not null ? @"\sqrt[" + RowFrom(idx, depth + 1) + "]{" + body + "}" : @"\sqrt{" + body + "}";
            }
            else if (FirstOf(n, ACC) is not null && AccCmd.TryGetValue(s, out string? acc))
            {
                core = acc + "{" + RowFrom(FirstOf(n, ACC), depth + 1) + "}";
            }
            else
            {
                core = LatexSym(s, var[n], cmd);
            }

            int? sub = FirstOf(n, SUB), sup = FirstOf(n, SUP);
            if (sub is null && sup is null) return core;
            bool wrap = core.StartsWith('\\') && core.Contains('{')
                        && !(core.StartsWith(VarCmd[1], StringComparison.Ordinal) || core.StartsWith(VarCmd[2], StringComparison.Ordinal)
                             || core.StartsWith(VarCmd[3], StringComparison.Ordinal));
            string o = wrap ? "{" + core + "}" : core;
            if (sub is not null) o += "_{" + RowFrom(sub, depth + 1) + "}";
            if (sup is not null) o += "^{" + RowFrom(sup, depth + 1) + "}";
            return o;
        }

        var outp = new List<(int, string)>();
        for (int n = 0; n < nNodes; n++)
            if (rel[n] == START) outp.Add((n, RowFrom(n, 0)));
        return outp;
    }
}
