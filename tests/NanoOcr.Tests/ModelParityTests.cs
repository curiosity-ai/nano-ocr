using System.Text.Json;
using NanoOcr.Onnx;

namespace NanoOcr.Tests;

/// <summary>
/// The ONNX interpreter against onnxruntime: every recorded run of every model on the corpus
/// (tools/reference/trace_models.py), fed the recorded inputs, must give the recorded outputs within tolerance.
/// </summary>
public class ModelParityTests
{
    public static TheoryData<string> Models() =>
        new(Directory.Exists(Path.Combine(TestData.Models ?? "", "")) && TestData.Models is { } m
            ? Directory.GetFiles(m, "*.onnx").Select(Path.GetFileName).Order()!
            : ["det.onnx"]);

    [Theory]
    [MemberData(nameof(Models))]
    public void RecordedRunsMatchOnnxRuntime(string model)
    {
        string models = TestData.RequireModels();
        string trace = TestData.RequireFixture("trace");
        IEnumerable<string> Runs(string dir) => File.Exists(Path.Combine(dir, "index.json"))
            ? JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "index.json"))).RootElement.EnumerateArray()
                .Where(e => e.GetProperty("model").GetString() == model)
                .Select(e => Path.Combine(dir, e.GetProperty("file").GetString()!))
            : [];
        var runs = Directory.GetDirectories(trace).Order().SelectMany(Runs)
            .Take(int.TryParse(Environment.GetEnvironmentVariable("NANO_PARITY_RUNS"), out int n) ? n : 12)
            .ToList();

        // Runs the corpus never makes (tools/reference/dump_onnx_extra.py): the graph models' gathered branch.
        if (TestData.Fixtures is { } fixtures && Directory.Exists(Path.Combine(fixtures, "onnx_extra")))
        {
            runs.AddRange(Runs(Path.Combine(fixtures, "onnx_extra")));
        }

        if (runs.Count == 0) Assert.Skip($"{model}: no recorded runs");
        var session = new InferenceSession(Path.Combine(models, model));
        var report = new List<string>();
        double worst = 0;
        string worstAt = "";
        long floats = 0, ints = 0;
        var ties = new List<string>();
        foreach (string file in runs)
        {
            var rec = Npz.Load(file);
            var feeds = rec.Where(kv => kv.Key.StartsWith("in.")).ToDictionary(kv => kv.Key[3..], kv => kv.Value);
            Tensor[] got = Environment.GetEnvironmentVariable("NANO_PARITY_UNFUSED") == "1" ? session.RunUnfused(feeds) : session.Run(feeds);
            for (int i = 0; i < session.OutputNames.Count; i++)
            {
                if (!rec.TryGetValue("out." + session.OutputNames[i], out Tensor? want)) continue;
                string name = session.OutputNames[i];
                int tv = session.OutputNames.ToList().IndexOf("topv");
                (Tensor, Tensor)? scores = name == "topi" && tv >= 0 && rec.TryGetValue("out.topv", out Tensor? wantScores) ? (wantScores, got[tv]) : null;
                var tieRows = new List<string>();
                string? err = Diff(want, got[i], IsLogOfLogistic(model, name == "topi" ? "topv" : name), scores, tieRows);
                ties.AddRange(tieRows.Select(t => $"{Path.GetFileName(Path.GetDirectoryName(file))}/{Path.GetFileName(file)} {name} {t}"));
                if (err is not null)
                {
                    report.Add($"{Path.GetFileName(Path.GetDirectoryName(file))}/{Path.GetFileName(file)} {session.OutputNames[i]}: {err}{Context(session, rec, got, i)}");
                }

                if (want.Type == ElementType.Float && got[i].Type == ElementType.Float && want.Shape.SequenceEqual(got[i].Shape))
                {
                    floats += want.Length;
                    double e = WorstError(want.Floats, got[i].Floats);
                    if (e > worst)
                    {
                        worst = e;
                        worstAt = $"{Path.GetFileName(Path.GetDirectoryName(file))}/{Path.GetFileName(file)} {session.OutputNames[i]}";
                    }
                }
                else
                {
                    ints += want.Length;
                }
            }
        }

        // NANO_PARITY_REPORT=<file>: one line per model, for the record (the library reads no environment; tests may).
        if (Environment.GetEnvironmentVariable("NANO_PARITY_REPORT") is { Length: > 0 } reportFile)
        {
            lock (ReportLock)
            {
                File.AppendAllText(reportFile, $"{model}\t{runs.Count} runs\t{floats} floats, worst |a-b|/(1+|a|) {worst:E2} ({worstAt})\t{ints} ints/bools\t{(report.Count == 0 ? "ok" : report.Count + " mismatches")}\t{ties.Count} near-ties\n{string.Concat(ties.Select(t => "    tie " + t + "\n"))}");
            }
        }

        Assert.True(report.Count == 0, string.Join("\n", report.Take(200)));
    }

    private static readonly Lock ReportLock = new();

    /// <summary>
    /// For an integer output that differs (a TopK's indices, say): the float outputs of the same shape at the first
    /// differing row, recorded and computed — the scores the indices were chosen by, which show the margin.
    /// </summary>
    private static string Context(InferenceSession session, Dictionary<string, Tensor> rec, Tensor[] got, int output)
    {
        Tensor want = rec["out." + session.OutputNames[output]];
        if (want.Type == ElementType.Float || !want.Shape.SequenceEqual(got[output].Shape) || want.Rank == 0)
        {
            return "";
        }

        long[] x = want.ToLongArray(), y = got[output].ToLongArray();
        int first = Enumerable.Range(0, x.Length).First(k => x[k] != y[k]);
        int row = want.Shape[^1], start = first / row * row;
        var text = new System.Text.StringBuilder();
        text.Append($"\n      want {session.OutputNames[output]}[{start}..] = [{string.Join(", ", x.Skip(start).Take(row))}]");
        text.Append($"\n      got                = [{string.Join(", ", y.Skip(start).Take(row))}]");
        for (int j = 0; j < session.OutputNames.Count; j++)
        {
            if (rec.TryGetValue("out." + session.OutputNames[j], out Tensor? f) && f.Type == ElementType.Float && f.Shape.SequenceEqual(want.Shape))
            {
                text.Append($"\n      want {session.OutputNames[j]} = [{string.Join(", ", f.Floats.Slice(start, row).ToArray().Select(v => v.ToString("R")))}]");
                text.Append($"\n      got  {session.OutputNames[j]} = [{string.Join(", ", got[j].Floats.Slice(start, row).ToArray().Select(v => v.ToString("R")))}]");
            }
        }

        return text.ToString();
    }

    /// <summary>The largest <c>|a - b| / (1 + |a|)</c> (the quantity the tolerance bounds).</summary>
    internal static double WorstError(ReadOnlySpan<float> want, ReadOnlySpan<float> got)
    {
        double worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            if (float.IsNaN(want[i]) && float.IsNaN(got[i])) continue;
            if (want[i] == got[i]) continue;
            double e = Math.Abs((double)want[i] - got[i]) / (1 + Math.Abs((double)want[i]));
            if (!(e <= worst)) worst = e;
        }

        return worst;
    }

    /// <summary>
    /// ONNX Runtime's logistic (MLAS, reproduced by <c>Activations.Logistic</c>) is <c>x·p(x²)/q(x²) + 1/2</c>: its result
    /// below 1/2 is quantized to steps of 2⁻²⁵ (the spacing of floats next to −1/2), so <c>log(sigmoid(x))</c> far in the
    /// tail moves in steps of <c>2⁻²⁵·e^|a|</c> — 0.011 at −12.8, 0.1 at −15 — and a logit that differs in its sixth digit
    /// can land a step or three away. ORT does the same to itself: the recognizer's run recorded with full graph
    /// optimization and the same run with its intermediate values exposed differ by a step at −15. The recognizers'
    /// <c>blank</c> and <c>topv</c> are such logs, so they are compared with this many steps on top of the relative
    /// tolerance.
    /// </summary>
    internal const int LogisticSteps = 4;

    private static readonly float LogisticStep = MathF.ScaleB(1f, -25);

    /// <summary>The tolerance for recorded value <paramref name="a"/>.</summary>
    private static float Tolerance(float a, bool logOfLogistic) =>
        1e-3f * (1 + MathF.Abs(a)) + (logOfLogistic && a < 0 ? LogisticSteps * LogisticStep * MathF.Exp(-a) : 0f);

    /// <summary>Outputs that are logs of ORT's logistic (see <see cref="LogisticSteps"/>): the recognizers' log-probabilities.</summary>
    internal static bool IsLogOfLogistic(string model, string output) => model.StartsWith("rec_topk", StringComparison.Ordinal) && output is "blank" or "topv";

    /// <summary>
    /// Null when equal within tolerance: floats |a-b| &lt;= 1e-3 * (1 + |a|) (plus <see cref="LogisticSteps"/> logistic
    /// steps for <paramref name="logOfLogistic"/> outputs), integers and bools exactly — except that when
    /// <paramref name="scores"/> (the recorded values the indices were ranked by, e.g. a TopK's values) is given, a row may
    /// order differently entries whose recorded scores are within tolerance of each other: a near-tie, counted in
    /// <paramref name="ties"/>.
    /// </summary>
    internal static string? Diff(Tensor want, Tensor got, bool logOfLogistic = false, (Tensor Want, Tensor Got)? scores = null, List<string>? ties = null)
    {
        if (!want.Shape.SequenceEqual(got.Shape)) return $"shape [{string.Join(",", got.Shape)}] vs [{string.Join(",", want.Shape)}]";
        if (want.Type == ElementType.Float && got.Type == ElementType.Float)
        {
            float worst = 0; int bad = 0, at = 0;
            ReadOnlySpan<float> a = want.Floats, b = got.Floats;
            for (int i = 0; i < a.Length; i++)
            {
                float d = MathF.Abs(a[i] - b[i]);
                if (d > Tolerance(a[i], logOfLogistic) || float.IsNaN(d) != (float.IsNaN(a[i]) && float.IsNaN(b[i])) && float.IsNaN(d)) { bad++; if (d > worst || float.IsNaN(d)) { worst = d; at = i; } }
            }

            return bad == 0 ? null : $"{bad}/{a.Length} floats differ, worst {worst} at {at} ({b[at]} vs {a[at]})";
        }

        long[] x = want.ToLongArray(), y = got.ToLongArray();
        int diff = 0, first = -1;
        int row = want.Rank == 0 ? 1 : want.Shape[^1];
        for (int r = 0; r * row < x.Length; r++)
        {
            var differing = Enumerable.Range(r * row, row).Where(i => x[i] != y[i]).ToList();
            if (differing.Count == 0) continue;
            if (scores is { } sc && NearTie(differing, sc.Want.Floats, sc.Got.Floats, logOfLogistic))
            {
                ties?.Add($"row {r}, ranks {string.Join(",", differing.Select(i => i - (r * row)))}: recorded [{string.Join(", ", differing.Select(i => $"{x[i]} @ {sc.Want.Floats[i]:R}"))}], computed [{string.Join(", ", differing.Select(i => $"{y[i]} @ {sc.Got.Floats[i]:R}"))}]");
                continue;
            }

            diff += differing.Count;
            if (first < 0) first = differing[0];
        }

        return diff == 0 ? null : $"{diff}/{x.Length} values differ, first at {first} ({y[first]} vs {x[first]})";
    }

    /// <summary>
    /// At every rank where the indices differ, the score computed for our candidate is within tolerance of the score
    /// recorded for ORT's: the two candidates are tied at the tolerance, and which one ranks first (or makes the top k
    /// at all) is decided by noise below it.
    /// </summary>
    private static bool NearTie(List<int> differing, ReadOnlySpan<float> want, ReadOnlySpan<float> got, bool logOfLogistic)
    {
        foreach (int i in differing)
        {
            if (!(MathF.Abs(want[i] - got[i]) <= Tolerance(want[i], logOfLogistic)))
            {
                return false;
            }
        }

        return true;
    }
}
