using System.Text.Json;
using MynaOcr.Core;
using MynaOcr.Pipeline;
using MynaOcr.Onnx;

namespace MynaOcr;

/// <summary>
/// Port of <c>route.py: RoutedRecognizer</c>: script-routed line recognition. A router picks each line's group (L:
/// Latin / Cyrillic / Greek, C: CJK, W: the other scripts, read by the router6-chosen expert), unsure lines are also
/// read by the runner-up group, and the passes of <c>__call__</c> follow (garbage recheck, W rescue, experts, CJK
/// rescue, handwriting reader, variant prior, homoglyphs, script consistency). A drop-in for <see cref="Recognizer"/>.
/// </summary>
public sealed class RoutedRecognizer
{
    private readonly Dictionary<string, Recognizer> _recs = [];
    private readonly Dictionary<string, Dictionary<string, string>> _experts = [];   // group -> {tag: key in _recs}, Python's order
    private readonly List<string> _expertGroups = [];
    private readonly IModelSession _router;
    private readonly IModelSession? _r6;
    private readonly Dictionary<int, string>? _variant;
    private readonly HashSet<int> _varSc = [], _varTc = [];
    private readonly Dictionary<string, int> _heights = [];

    // per call
    private Probs? _p6, _p3;
    private IReadOnlyList<InkCrop>? _p6Crops;   // ReadingTuning.LazyExpertRouter: the crops router6 has not seen yet
    private double[] _q = [];
    private HashSet<int> _wtop = [];
    private bool _tallOk = true;
    private List<int> _lastCjk = [];

    /// <summary><c>RoutedRecognizer(models, threads)</c>: the group recognizers of the folder <paramref name="models"/>.</summary>
    public RoutedRecognizer(ModelProvider provider, string models)
    {
        string M(string f) => Path.Combine(models, f);
        Main = new Recognizer(provider, M("rec.onnx"), M("meta.json"));
        _recs["L"] = Main;
        _recs["C"] = new Recognizer(provider, M("rec_C.onnx"), M("meta_C.json"));
        _recs["W"] = new Recognizer(provider, M("rec_W.onnx"), M("meta_W.json"));
        bool LexOk(string n) => File.Exists(M(n + ".txt")) || Directory.EnumerateFiles(models, n + "*.marisa").Any()
                                || Directory.EnumerateFiles(models, n + "*.words.fc16.npz").Any();
        if (provider.ModelExists(M("rec_topk.onnx")) && LexOk("lexicon_L"))
            Main.EnableLexicon(M("rec_topk.onnx"), M("lexicon_L.txt"));
        if (provider.ModelExists(M("router6.onnx"))) _r6 = provider.Open(M("router6.onnx"));
        bool lexw = LexOk("lexicon_W");
        if (lexw && provider.ModelExists(M("rec_topk_W.onnx")) && _r6 is null)
            _recs["W"].EnableLexicon(M("rec_topk_W.onnx"), M("lexicon_W.txt"), "w");
        if (provider.ModelExists(M("rec_topk_C.onnx")) && File.Exists(M("charlm_C.npz")))
            _recs["C"].EnableCharLM(M("rec_topk_C.onnx"), M("charlm_C.npz"));
        foreach (var (g, table) in Route.Experts)
        {
            foreach (var (tag, _) in table)
            {
                if (!File.Exists(M($"meta_{g}_{tag}.json")) ||
                    !(provider.ModelExists(M($"rec_{g}_{tag}.onnx")) || provider.ModelExists(M($"rec_topk_{g}_{tag}.onnx"))))
                    continue;
                var r = new Recognizer(provider, M($"rec_{g}_{tag}.onnx"), M($"meta_{g}_{tag}.json"));
                string tk = M($"rec_topk_{g}_{tag}.onnx");
                if (g == "W" && (_recs["W"].Lex is not null || (_r6 is not null && lexw)) && provider.ModelExists(tk))
                    r.EnableLexicon(tk, M("lexicon_W.txt"), "w");
                if (g == "C" && _recs["C"].Clm is not null && provider.ModelExists(tk))
                    r.EnableCharLM(tk, M("charlm_C.npz"));
                _recs[$"{g}_{tag}"] = r;
                if (!_experts.TryGetValue(g, out var d))
                {
                    _experts[g] = d = [];
                    _expertGroups.Add(g);
                }

                d[tag] = $"{g}_{tag}";
            }
        }

        if (provider.ModelExists(M("rec_H.onnx")) || provider.ModelExists(M("rec_topk_H.onnx")))
        {
            _recs["H"] = new Recognizer(provider, M("rec_H.onnx"), M("meta_H.json"));
            if (provider.ModelExists(M("rec_topk_H.onnx")) && Main.Lex is not null)
            {
                _recs["H"].EnableLexicon(M("rec_topk_H.onnx"), M("lexicon_L.txt"));
                _recs["H"].Lex!.TwinMargin = Route.HwTwinMargin;
            }
            // the handwriting gate (hw_gate.npz) is not in the released folder: no gate, last_hwp stays None
        }

        foreach (var (g, r) in _recs)
            if (r.HScale != Main.HScale || r.Dy != Main.Dy)
                throw new InvalidDataException($"group {g} model's line geometry ({r.HScale}, {r.Dy}) differs from the L model's ({Main.HScale}, {Main.Dy})");
        foreach (var (g, r) in _recs) _heights[g] = r.RecHeight;
        var hs = _heights.Values.Where(h => h != 32).Distinct().ToList();
        if (hs.Count > 1) throw new InvalidDataException("group models use more than one crop height besides 32");
        Hi = hs.Count == 1 ? hs[0] : 0;
        _router = provider.Open(M("router.onnx"));
        if (File.Exists(M("variant_map.json")))
        {
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(M("variant_map.json")));
            JsonElement vm = doc.RootElement;
            _variant = [];
            foreach (string part in new[] { "to_sc", "jp_to_sc" })
                foreach (JsonProperty p in vm.GetProperty(part).EnumerateObject())
                    _variant[PyText.Ord(p.Name)] = p.Value.GetString()!;
            foreach (JsonElement e in vm.GetProperty("sc_only").EnumerateArray()) _varSc.Add(PyText.Ord(e.GetString()!));
            foreach (JsonElement e in vm.GetProperty("tc_only").EnumerateArray()) _varTc.Add(PyText.Ord(e.GetString()!));
            foreach (JsonProperty p in vm.GetProperty("jp_to_sc").EnumerateObject()) _varTc.Add(PyText.Ord(p.Name));
        }
    }

    /// <summary>The settings where the reading departs from Python's (<see cref="ReadingTuning.Python"/> by default).</summary>
    public ReadingTuning Tuning
    {
        get => _tuning;
        set
        {
            _tuning = value;
            foreach (Recognizer r in _recs.Values)
            {
                r.BatchLines = value.RecognizerBatch;
                r.BatchWidth = value.RecognizerBatchWidth;
            }
        }
    }

    private ReadingTuning _tuning = ReadingTuning.Python;

    /// <summary><c>main</c>: the L recognizer (its <see cref="Recognizer.Lex"/> set is the pipeline's <c>render.VOCAB</c>).</summary>
    public Recognizer Main { get; }

    /// <summary><c>recs</c>: every recognizer by key (L, C, W, H, C_k, W_wina, ...).</summary>
    public IReadOnlyDictionary<string, Recognizer> Recs => _recs;

    /// <summary><c>hi</c>: the taller crop height the group models read (0: none).</summary>
    public int Hi { get; }

    /// <summary><c>tall</c>: per call, taller strips for the TALL_KEYS experts (set by the pipeline, or null).</summary>
    public IReadOnlyList<IHiCrop>? Tall { get; set; }

    /// <summary><c>last_src</c>: per line of the last call, the group whose reading was kept (L, C, W or H).</summary>
    public List<string?> LastSrc { get; set; } = [];

    /// <summary><c>last_alt</c>: lines whose L reading the handwriting reader replaced -> that L reading.</summary>
    public Dictionary<int, Reading> LastAlt { get; set; } = [];

    /// <summary><c>last_hwp</c>: the handwriting gate's page score (always null: the released folder has no gate).</summary>
    public double? LastHwp { get; set; }

    /// <summary><c>line_geometry</c>.</summary>
    public (float[] Centre, double H) LineGeometry(float[] centre, double h) => Main.LineGeometry(centre, h);

    /// <summary>A numpy 2-D probability array whose dtype (float32 or float64) decides the arithmetic.</summary>
    private sealed class Probs(double[] v, int rows, int cols, bool f32)
    {
        public readonly double[] V = v;
        public readonly int Rows = rows, Cols = cols;
        public readonly bool F32 = f32;
        public double this[int r, int c] => V[r * Cols + c];
    }

    /// <summary><c>RoutedRecognizer.probs</c>.</summary>
    private Probs RouteProbs(IReadOnlyList<InkCrop> crops)
    {
        if (_r6 is not null && _tuning.LazyExpertRouter)
        {
            _p6 = null;
            _p6Crops = crops;   // router6 runs when a line is first read as W
            return _p3 = WindowProbs(crops, _router);
        }

        if (_r6 is not null)
        {
            Probs? p6 = null, p3 = null;   // two models on the same windows: at once
            Parallelism.Jobs([1.0, 1.0], j =>
            {
                if (j == 0) p6 = WindowProbs(crops, _r6);
                else p3 = WindowProbs(crops, _router);
            });
            (_p6, _p3, _p6Crops) = (p6, p3, null);
            return _p3!;
        }

        return WindowProbs(crops, _router);
    }

    /// <summary><c>RoutedRecognizer._probs</c>: a wide line is also judged on its middle RW columns; the mean over its windows.</summary>
    private Probs WindowProbs(IReadOnlyList<InkCrop> crops, IModelSession sess)
    {
        var wins = new List<InkCrop>();
        var own = new List<int>();
        for (int k = 0; k < crops.Count; k++)
        {
            InkCrop c = crops[k];
            int w = c.Width;
            wins.Add(c.Columns(0, Route.RW));
            own.Add(k);
            if (w > 1.5 * Route.RW)
            {
                int m = w / 2;
                wins.Add(c.Columns(Math.Max(0, m - Route.RW / 2), m - Route.RW / 2 + Route.RW));
                own.Add(k);
            }
        }

        if (wins.Count == crops.Count) return Probs1(crops, sess);
        Probs pw = Probs1(wins, sess);
        int C = pw.Cols;
        var acc = new float[crops.Count * C];   // np.add.at on a float32 array
        var cnt = new long[crops.Count];
        for (int i = 0; i < wins.Count; i++)
        {
            for (int c = 0; c < C; c++) acc[own[i] * C + c] += (float)pw[i, c];
            cnt[own[i]]++;
        }

        var outp = new double[crops.Count * C];   // float32 / int64 -> float64
        for (int k = 0; k < crops.Count; k++)
            for (int c = 0; c < C; c++) outp[k * C + c] = acc[k * C + c] / (double)cnt[k];
        return new Probs(outp, crops.Count, C, false);
    }

    /// <summary><c>RoutedRecognizer._probs1</c>: softmax of the router's logits on each line's first RW columns (float32).</summary>
    private static Probs Probs1(IReadOnlyList<InkCrop> crops, IModelSession sess)
    {
        int nb = (crops.Count + Route.RouterBatch - 1) / Route.RouterBatch;
        var parts = new float[nb][];
        var cs = new int[nb];
        // the batches are independent: run at once, each with its share of the threads
        Parallelism.Jobs([.. Enumerable.Range(0, nb).Select(b => (double)Math.Min(Route.RouterBatch, crops.Count - (b * Route.RouterBatch)))], b =>
        {
            int i = b * Route.RouterBatch;
            var part = crops.Skip(i).Take(Route.RouterBatch).Select(c => c.Columns(0, Route.RW)).ToList();
            int W = Math.Max(8, (int)(Math.Ceiling(part.Max(c => c.Width) / 8.0) * 8));
            Tensor x = Tensor.Float([part.Count, 1, 32, W], clear: true);
            Span<float> xs = x.Floats;
            var widths = new long[part.Count];
            for (int j = 0; j < part.Count; j++)
            {
                widths[j] = part[j].Width;
                for (int r = 0; r < 32; r++) part[j].Row(r).CopyTo(xs.Slice((j * 32 + r) * W, part[j].Width));
            }

            Tensor[] o = sess.Run(null, new Dictionary<string, Tensor> { ["x"] = x, ["widths"] = Tensor.FromLongs(widths, part.Count) });
            x.Release();
            Tensor lg = o[0];
            int C = lg.Shape[1];
            float[] l = lg.Floats.ToArray();
            foreach (Tensor t in o) t.Release();
            var e = new float[C];
            var p = new float[part.Count * C];
            for (int j = 0; j < part.Count; j++)
            {
                float mx = l[j * C];
                for (int c = 1; c < C; c++) mx = Math.Max(mx, l[j * C + c]);   // np.max (no NaN here)
                for (int c = 0; c < C; c++) e[c] = MathF.Exp(l[j * C + c] - mx);
                float s = Py.PairwiseSum(e);
                for (int c = 0; c < C; c++) p[j * C + c] = e[c] / s;
            }

            parts[b] = p;
            cs[b] = C;
        });
        int C0 = nb > 0 ? cs[0] : 3;
        var all = new double[crops.Count * C0];
        int at = 0;
        foreach (float[] p in parts)
            foreach (float v in p) all[at++] = v;
        return new Probs(all, crops.Count, C0, true);
    }

    /// <summary><c>RoutedRecognizer.route</c>: per line the group index, the runner-up (-1 when sure), the best group other than L.</summary>
    private (int[] Top, int[] Second, int[] Other) RouteLines(IReadOnlyList<InkCrop> crops)
    {
        Probs p0 = RouteProbs(crops);
        int n = p0.Rows, C = p0.Cols;
        var p = new double[p0.V.Length];   // np.clip(p, 1e-6, 1.0), same dtype
        double lo = p0.F32 ? (float)1e-6 : 1e-6;
        for (int i = 0; i < p.Length; i++) p[i] = Math.Clamp(p0.V[i], lo, 1.0);
        var w = new double[n];
        for (int k = 0; k < n; k++) w[k] = Math.Min(crops[k].Width, Route.RW);
        double wsum = PyDouble.PairwiseSum((ReadOnlySpan<double>)w);
        var page = new double[C];
        for (int k = 0; k < n; k++)
            for (int c = 0; c < C; c++) page[c] += p[k * C + c] * w[k];   // float64, summed down the rows in order
        for (int c = 0; c < C; c++) page[c] = Math.Clamp(page[c] / Math.Max(wsum, 1.0), 1e-6, 1.0);
        var q = new double[n * C];
        var top = new int[n];
        var second = new int[n];
        var other = new int[n];
        var s = new double[C];
        for (int k = 0; k < n; k++)
        {
            double mx = double.NegativeInfinity;
            for (int c = 0; c < C; c++)
            {
                double lp = p0.F32 ? MathF.Log((float)p[k * C + c]) : Math.Log(p[k * C + c]);
                s[c] = lp + Route.Page * Math.Log(page[c]);
                mx = Math.Max(mx, s[c]);
            }

            for (int c = 0; c < C; c++) q[k * C + c] = Math.Exp(s[c] - mx);
            double sum = PyDouble.PairwiseSum((ReadOnlySpan<double>)q.AsSpan(k * C, C));
            for (int c = 0; c < C; c++) q[k * C + c] /= sum;
            int[] order = ArgSortDesc(q.AsSpan(k * C, C));
            top[k] = order[0];
            other[k] = order[1] == 0 ? order[2] : order[1];
            bool sure = q[k * C + top[k]] >= Route.Sure;
            second[k] = sure ? -1 : order[1];
        }

        _q = q;
        return (top, second, other);
    }

    /// <summary><c>np.argsort(-v)</c> for a short row: descending, ties in index order.</summary>
    private static int[] ArgSortDesc(ReadOnlySpan<double> v)
    {
        double[] a = v.ToArray();
        return [.. Enumerable.Range(0, a.Length).OrderBy(i => -a[i])];
    }

    private static int ArgMax(Probs p, int row, int from)
    {
        int best = from;
        for (int c = from + 1; c < p.Cols; c++)
            if (p[row, c] > p[row, best]) best = c;
        return best - from;
    }

    /// <summary><c>RoutedRecognizer._read(g, idx, crops, hi)</c>: lines idx read by group g's model (xs in crop columns).</summary>
    private Reading[] ReadGroup(string g, int[] idx, IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi)
    {
        if (g == "W" && _r6 is not null && _p6Crops is not null)
        {
            _p6 = WindowProbs(_p6Crops, _r6);   // the probabilities RouteProbs would have computed
            _p6Crops = null;
        }

        if (g == "W" && _r6 is not null && _p6 is not null) return ReadW(idx, crops, hi);
        if (_heights[g] == 32) return [.. _recs[g].Read([.. idx.Select(k => crops[k])])];
        Dictionary<int, IHiCrop> hiMap;
        if (hi is null)   // callers without hi crops (orientation checks): the crop scaled up
        {
            int h = _heights[g];
            hiMap = idx.Distinct().ToDictionary(k => k, k => (IHiCrop)InkResize.Linear(
                crops[k], Math.Max(8, (int)Py.Round(crops[k].Width * h / 32.0)), h));
        }
        else
        {
            hiMap = idx.Distinct().ToDictionary(k => k, k => hi[k]);
        }

        bool tall = Route.TallKeys.Contains(g) && Tall is not null && _tallOk;
        var hk = idx.Distinct().ToDictionary(k => k, k => (tall ? Tall![k] : hiMap[k]).Get());
        var res = _recs[g].Read([.. idx.Select(k => hk[k])]);
        var outp = new Reading[idx.Length];
        for (int i = 0; i < idx.Length; i++)
        {
            int k = idx[i];
            double f = crops[k].Width / (double)Math.Max(hk[k].Width, 1);
            outp[i] = res[i] with { Xs = [.. res[i].Xs.Select(x => x * f)] };
        }

        return outp;
    }

    private static readonly string[] WTags = ["wina", "winb", "woth", "wsea"];

    private bool HasW(string tag) => _experts.TryGetValue("W", out var d) && d.ContainsKey(tag);

    /// <summary>The router6 branch of <c>_read</c>: each W line read by the expert router6 picks.</summary>
    private Reading[] ReadW(int[] idx, IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi)
    {
        Probs p6 = _p6!;
        int[] ex = [.. idx.Select(k => ArgMax(p6, k, 2))];
        var outp = new Reading?[idx.Length];
        for (int e = 0; e < 4; e++)
        {
            int[] sel = [.. Enumerable.Range(0, idx.Length).Where(j => ex[j] == e)];
            if (sel.Length > 0 && HasW(WTags[e]))
            {
                var r = ReadGroup(_experts["W"][WTags[e]], [.. sel.Select(j => idx[j])], crops, hi);
                for (int q = 0; q < sel.Length; q++) outp[sel[q]] = r[q];
            }
        }

        Probs? p3 = _p3;
        if (p3 is not null)
        {
            HashSet<int> wtop = Route.R6Fix ? _wtop : [];
            var weak = Enumerable.Range(0, idx.Length)
                .Where(j => outp[j] is not null && p3[idx[j], 2] < 0.5 && !wtop.Contains(idx[j])).ToList();
            if (weak.Count > 0)
            {
                double pageW = 0;
                if (p3.Rows > 0)
                {
                    int cnt = 0;
                    double t9 = p3.F32 ? (float)0.9 : 0.9;   // NEP 50: the Python float is compared as float32
                    for (int r = 0; r < p3.Rows; r++) if (p3[r, 2] >= t9) cnt++;
                    pageW = cnt / (double)p3.Rows;
                }

                double margin = pageW >= Route.FbPageW ? Route.FbMargin : Route.FbMarginHi;
                var cands = weak.ToDictionary(j => j, j => new List<(int E, Reading R)> { (ex[j], outp[j]!) });
                bool NativeOk(int e, Reading? r) => r is not null && r.Text.Length > 0
                    && PyText.Count(r.Text, c => Route.InRanges(c, Route.ExpertRanges("W", WTags[e]))) >= Route.FbNative;
                var lazyDone = weak.Where(j => Route.FbLazy != 0 && NativeOk(ex[j], outp[j]) && outp[j]!.Conf >= Route.FbLazy).ToHashSet();
                for (int e = 0; e < 4; e++)
                {
                    int[] sel = [.. weak.Where(j => ex[j] != e && !lazyDone.Contains(j) && p6[idx[j], 2 + e] >= Route.FbP6Min)];
                    if (sel.Length > 0 && HasW(WTags[e]))
                    {
                        var r = ReadGroup(_experts["W"][WTags[e]], [.. sel.Select(j => idx[j])], crops, hi);
                        for (int q = 0; q < sel.Length; q++) cands[sel[q]].Add((e, r[q]));
                    }
                }

                foreach (int j in weak)
                {
                    var ok = cands[j].Where(er => NativeOk(er.E, er.R)).ToList();
                    if (ok.Count > 0)
                    {
                        var best = ok[0];
                        foreach (var er in ok)
                            if (er.R.Conf > best.R.Conf) best = er;   // max(): the first of the most confident
                        outp[j] = new Reading(best.R.Text, best.R.Conf - margin, best.R.Xs);
                    }
                    else
                    {
                        outp[j] = new Reading(outp[j]!.Text, 0.0, outp[j]!.Xs);
                    }
                }
            }
        }

        // unsure between experts: also read by the runner-up expert, the more confident reading kept
        var order = new int[idx.Length][];
        var unsure = new List<int>();
        for (int j = 0; j < idx.Length; j++)
        {
            var pw = new double[4];
            for (int c = 0; c < 4; c++) pw[c] = p6[idx[j], 2 + c];
            double sum;
            if (p6.F32)
            {
                float fs = 0;
                for (int c = 0; c < 4; c++) fs += (float)pw[c];
                fs = Math.Max(fs, (float)1e-9);
                for (int c = 0; c < 4; c++) pw[c] = (float)pw[c] / fs;
            }
            else
            {
                sum = 0;
                for (int c = 0; c < 4; c++) sum += pw[c];
                sum = Math.Max(sum, 1e-9);
                for (int c = 0; c < 4; c++) pw[c] /= sum;
            }

            order[j] = ArgSortDesc(pw);
            if (pw[order[j][0]] < (p6.F32 ? (float)Route.R6Sure : Route.R6Sure)) unsure.Add(j);
        }

        if (p3 is not null)
        {
            HashSet<int> wtop = Route.R6Fix ? _wtop : [];
            unsure = [.. unsure.Where(j => p3[idx[j], 2] >= 0.5 || wtop.Contains(idx[j]))];
        }

        for (int e = 0; e < 4; e++)
        {
            int[] sel = [.. unsure.Where(j => order[j][1] == e && outp[j] is not null)];
            if (sel.Length > 0 && HasW(WTags[e]))
            {
                var r = ReadGroup(_experts["W"][WTags[e]], [.. sel.Select(j => idx[j])], crops, hi);
                for (int q = 0; q < sel.Length; q++)
                    if (r[q].Text.Length > 0 && r[q].Conf > outp[sel[q]]!.Conf) outp[sel[q]] = r[q];
            }
        }

        int[] missing = [.. Enumerable.Range(0, idx.Length).Where(j => outp[j] is null)];
        if (missing.Length > 0)   // an expert not in the folder: the first available one
        {
            string key = _experts["W"].Values.First();
            var r = ReadGroup(key, [.. missing.Select(j => idx[j])], crops, hi);
            for (int q = 0; q < missing.Length; q++) outp[missing[q]] = r[q];
        }

        return [.. outp.Select(r => r!)];
    }

    /// <summary>
    /// <c>RoutedRecognizer.__call__(crops, hi)</c>: crops are 32-row line crops; hi the same lines cut at <see cref="Hi"/>
    /// rows, when a group model reads taller crops (null: scaled up from the crops).
    /// </summary>
    public List<Reading> Read(IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi = null)
    {
        if (crops.Count == 0) return [];
        var (top, second, other) = RouteLines(crops);
        _wtop = [.. Enumerable.Range(0, top.Length).Where(k => top[k] == 2)];
        _tallOk = Route.TallPage <= 0 || (top.Length > 0 && top.Count(t => t == 2) / (double)top.Length >= Route.TallPage);
        var outp = new Reading?[crops.Count];
        var src = new string?[crops.Count];
        LastAlt = [];
        LastHwp = null;
        for (int gi = 0; gi < 3; gi++)
        {
            int[] idx = [.. Enumerable.Range(0, top.Length).Where(k => top[k] == gi)];
            if (idx.Length == 0) continue;
            var r = ReadGroup(Route.Groups[gi], idx, crops, hi);
            for (int q = 0; q < idx.Length; q++)
            {
                outp[idx[q]] = r[q];
                src[idx[q]] = Route.Groups[gi];
            }
        }

        for (int gi = 0; gi < 3; gi++)   // unsure lines: the runner-up group's reading, if more confident
        {
            int[] idx = [.. Enumerable.Range(0, second.Length).Where(k => second[k] == gi)];
            if (idx.Length == 0) continue;
            var r = ReadGroup(Route.Groups[gi], idx, crops, hi);
            for (int q = 0; q < idx.Length; q++)
            {
                if (r[q].Conf > outp[idx[q]]!.Conf)
                {
                    outp[idx[q]] = r[q];
                    src[idx[q]] = Route.Groups[gi];
                }
            }
        }

        if (Main.Lex is not null) RecheckGarbage(outp, top, other, crops, hi, src);
        if (Route.WRescue) WRescueLines(outp, src, top, crops, hi);
        if (_experts.Count > 0) ExpertPass(outp, src, crops, hi);
        _lastCjk = [];
        if (Route.CjkRescue) CjkRescueLines(outp, src, top, crops, hi);
        if (_experts.Count > 0 && Route.ExpertAfterCjk && _lastCjk.Count > 0)
            ExpertPass(outp, src, crops, hi, only: [.. _lastCjk], needKo: true);
        if (_recs.ContainsKey("H")) Hand(outp, src, crops, hi);
        if (_variant is not null) Variants(outp, src);
        if (Route.Homoglyph)
        {
            for (int k = 0; k < outp.Length; k++)
            {
                if (src[k] is "L" or "H" && outp[k] is { Text.Length: > 0 } r)
                {
                    string t2 = Route.HomoglyphFix(r.Text);
                    if (t2 != r.Text) outp[k] = r with { Text = t2 };
                }
            }
        }

        if (Route.ScriptFixOn)
        {
            int[] ks = [.. Enumerable.Range(0, outp.Length).Where(k => src[k] is "L" or "H" && outp[k] is { Text.Length: > 0 })];
            var fixedTexts = ScriptFix.FixPageCedilla([.. ks.Select(k => ScriptFix.FixLine(outp[k]!.Text))]);
            for (int q = 0; q < ks.Length; q++)
                if (fixedTexts[q] != outp[ks[q]]!.Text) outp[ks[q]] = outp[ks[q]]! with { Text = fixedTexts[q] };
        }

        LastSrc = [.. src];
        return [.. outp.Select(r => r!)];
    }

    /// <summary><c>RoutedRecognizer._w_rescue</c>: low-confidence L lines on a mostly-W page, read again by W.</summary>
    private void WRescueLines(Reading?[] outp, string?[] src, int[] top, IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi)
    {
        if (top.Length == 0 || top.Count(t => t == 2) / (double)top.Length < Route.WPage) return;
        int C = 3;
        int[] ks = [.. Enumerable.Range(0, outp.Length).Where(k => src[k] == "L" && outp[k] is not null && outp[k]!.Conf < Route.WConf && _q[k * C + 2] >= Route.WPc)];
        if (ks.Length == 0) return;
        static bool Wl(string t) => PyText.Any(t, c => PyUnicode.IsAlpha(c) && c >= 0x0530 && c < 0x2000);
        var r = ReadGroup("W", ks, crops, hi);
        for (int q = 0; q < ks.Length; q++)
        {
            int k = ks[q];
            if (r[q].Text.Length > 0 && Wl(r[q].Text) && r[q].Conf >= outp[k]!.Conf + Route.WGain)
            {
                outp[k] = r[q];
                src[k] = "W";
            }
        }
    }

    /// <summary><c>RoutedRecognizer._cjk_rescue</c>: low-confidence L lines on a mostly-CJK page, read again by C.</summary>
    private void CjkRescueLines(Reading?[] outp, string?[] src, int[] top, IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi)
    {
        if (top.Length == 0 || top.Count(t => t == 1) / (double)top.Length < Route.CjkPage) return;
        int C = 3;
        int[] ks = [.. Enumerable.Range(0, outp.Length).Where(k => src[k] == "L" && outp[k] is not null && outp[k]!.Conf < Route.CjkConf && _q[k * C + 1] >= Route.CjkPc)];
        if (ks.Length == 0) return;
        static bool Cjk(string t) => PyText.Any(t, c => c is >= 0x3040 and <= 0x30FF or >= 0x3400 and <= 0x9FFF or >= 0xAC00 and <= 0xD7AF);
        var r = ReadGroup("C", ks, crops, hi);
        for (int q = 0; q < ks.Length; q++)
        {
            int k = ks[q];
            if (r[q].Text.Length > 0 && Cjk(r[q].Text) && r[q].Conf >= outp[k]!.Conf + Route.CjkGain)
            {
                outp[k] = r[q];
                src[k] = "C";
                _lastCjk.Add(k);
            }
        }
    }

    /// <summary><c>RoutedRecognizer._hand</c>: low-confidence L lines read again by the handwriting reader.</summary>
    private void Hand(Reading?[] outp, string?[] src, IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi)
    {
        double hwConf = _tuning.HandwritingConfidence, lexSkip = _tuning.HandwritingLexiconSkip;
        int[] ks = [.. Enumerable.Range(0, outp.Length).Where(k => src[k] == "L" && outp[k] is not null && outp[k]!.Conf < hwConf
                                                                && PyText.Count(outp[k]!.Text, PyUnicode.IsAlnum) >= 2)];
        LastHwp = null;   // no gate: P is empty
        if (_tuning.HandwritingPageShare > 0)   // not Python's: a page that reads like print skips the reader
        {
            int n = 0, low = 0;
            for (int k = 0; k < outp.Length; k++)
            {
                if (src[k] != "L" || outp[k] is null || PyText.Count(outp[k]!.Text, PyUnicode.IsAlnum) < 2) continue;
                n++;
                if (outp[k]!.Conf < _tuning.HandwritingPageConfidence) low++;
            }

            if (low < _tuning.HandwritingPageShare * n || n == 0) return;
        }

        if (lexSkip > 0 && Main.Lex is not null)   // HW_LEXSKIP
        {
            WordList vocab = Main.Lex.Set;
            bool Clean(string t)
            {
                var ws = Lexicon.Words(t).Where(w => PyText.Len(w) >= 3).ToList();
                return ws.Count > 0 && ws.All(w => vocab.Contains(PyText.Lower(w)));
            }

            ks = [.. ks.Where(k => !(outp[k]!.Conf >= lexSkip && Clean(outp[k]!.Text)))];
        }
        if (ks.Length == 0) return;
        var rH = ReadGroup("H", ks, crops, hi);
        var before = ks.ToDictionary(k => k, k => outp[k]!);
        static List<int> Acc(string t) => PyText.SortedWhere(t, c => PyUnicode.IsAlpha(c) && c >= 0x80);
        for (int q = 0; q < ks.Length; q++)
        {
            int k = ks[q];
            Reading r = rH[q];
            List<int> a = Acc(outp[k]!.Text);
            if (Route.HwDiac && a.Count > 0 && !Acc(r.Text).SequenceEqual(a)) continue;
            if (r.Conf > outp[k]!.Conf + Route.HwGain)
            {
                if (Route.HwLexArb && Main.Lex is not null && Route.LexHarm(outp[k]!.Text, r.Text, Main.Lex.Set) > 0) continue;
                outp[k] = r;
                src[k] = "H";
            }
        }

        foreach (int k in ks)
            if (!ReferenceEquals(outp[k], before[k])) LastAlt[k] = before[k];
    }

    /// <summary><c>RoutedRecognizer._variants</c>: the page-level Simplified / Traditional / Japanese prior on C lines.</summary>
    private void Variants(Reading?[] outp, string?[] src)
    {
        int[] ks = [.. Enumerable.Range(0, outp.Length).Where(k => src[k] is "C" or "C_k" && outp[k] is { Text.Length: > 0 })];
        if (ks.Length == 0) return;
        string txt = string.Concat(ks.Select(k => outp[k]!.Text));
        int sc = PyText.Count(txt, _varSc.Contains), tc = PyText.Count(txt, _varTc.Contains);
        int kana = PyText.Count(txt, c => c is >= 0x3040 and <= 0x30FF), n = PyText.Count(txt, c => c is >= 0x3400 and <= 0x9FFF);
        if (sc < Route.VarMin || sc < Route.VarRatio * tc || kana >= 0.05 * Math.Max(n, 1)) return;
        foreach (int k in ks)
        {
            Reading r = outp[k]!;
            var sb = new System.Text.StringBuilder();
            foreach (System.Text.Rune ch in r.Text.EnumerateRunes())
                sb.Append(_variant!.TryGetValue(ch.Value, out string? v) ? v : ch.ToString());
            string t2 = sb.ToString();
            if (t2 != r.Text) outp[k] = r with { Text = t2 };
        }
    }

    /// <summary><c>RoutedRecognizer._experts</c>: lines a group model read as scripts one of its experts covers, read again by that expert.</summary>
    private void ExpertPass(Reading?[] outp, string?[] src, IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi,
        HashSet<int>? only = null, bool needKo = false)
    {
        foreach (string g in _expertGroups)
        {
            if (g == "W" && _r6 is not null) continue;
            Dictionary<string, string> tags = _experts[g];
            var table = Route.Experts.First(e => e.Group == g).Tags.Where(t => tags.ContainsKey(t.Tag)).ToList();
            int[] mine = [.. Enumerable.Range(0, outp.Length).Where(k => src[k] == g && outp[k] is not null)];
            if (mine.Length == 0 || (only is not null && !mine.Any(only.Contains))) continue;
            var per = mine.ToDictionary(k => k, k => Route.ExpertOf(outp[k]!.Text, table));
            var tot = new List<(string Tag, int N)>();
            foreach (int k in mine)
            {
                var (t, cnt) = per[k];
                if (t is null) continue;
                int i = tot.FindIndex(e => e.Tag == t);
                if (i < 0) tot.Add((t, cnt));
                else tot[i] = (t, tot[i].N + cnt);
            }

            string? page = null;
            if (tot.Count > 0)
            {
                var best = tot[0];
                foreach (var e in tot) if (e.N > best.N) best = e;
                page = best.Tag;
            }

            bool koPage = false;
            if ((Route.KoMin1 || needKo) && g == "C" && tags.ContainsKey("k"))
            {
                string allt = string.Concat(outp.Where(r => r is not null).Select(r => r!.Text));
                var kr = Route.ExpertRanges("C", "k");
                int nKo = PyText.Count(allt, c => Route.InRanges(c, kr));
                koPage = nKo >= 20 && nKo >= 0.3 * Math.Max(1, PyText.Count(allt, PyUnicode.IsAlpha));
            }

            if (needKo && !koPage) continue;
            var want = new List<(string Tag, List<int> Ks)>();
            foreach (int k in only is null ? mine : mine.Where(only.Contains))
            {
                var (t, cnt) = per[k];
                if (cnt < Route.ExpertMin)
                    t = t is null && !PyText.Any(outp[k]!.Text, PyUnicode.IsAlpha) ? page
                        : cnt >= 2 || (koPage && t == "k" && cnt >= 1) ? t : null;
                if (t is null) continue;
                int i = want.FindIndex(e => e.Tag == t);
                if (i < 0) want.Add((t, [k]));
                else want[i].Ks.Add(k);
            }

            for (int i = 0; i < want.Count; i++)
            {
                if (Route.ExpertExclude.TryGetValue(want[i].Tag, out var ex))
                    want[i] = (want[i].Tag, [.. want[i].Ks.Where(k => !PyText.Any(outp[k]!.Text, c => Route.InRanges(c, ex)))]);
            }

            foreach (var (t, ks) in want)
            {
                if (ks.Count == 0) continue;
                var r = ReadGroup(tags[t], [.. ks], crops, hi);
                for (int q = 0; q < ks.Count; q++)
                    if (r[q].Text.Length > 0 && r[q].Conf >= outp[ks[q]]!.Conf - Route.ExpertSlack) outp[ks[q]] = r[q];
            }
        }
    }

    /// <summary><c>RoutedRecognizer._recheck_garbage</c>: L lines read as mostly out-of-vocabulary words, also read by their best other group.</summary>
    private void RecheckGarbage(Reading?[] outp, int[] top, int[] other, IReadOnlyList<InkCrop> crops, IReadOnlyList<IHiCrop>? hi, string?[] src)
    {
        WordList vocab = Main.Lex!.Set;
        var cand = new List<int>();
        for (int k = 0; k < top.Length; k++)
        {
            if (top[k] != 0) continue;
            Reading r = outp[k]!;
            var ws = Lexicon.Words(r.Text).Where(w => PyText.Len(w) >= 3).ToList();
            if (ws.Count >= 3 && r.Conf < Route.GarbConf && ws.Count(w => !vocab.Contains(PyText.Lower(w))) / (double)ws.Count >= Route.Garb)
                cand.Add(k);
        }

        if (cand.Count == 0) return;
        foreach (var (gi, g) in new[] { (2, "W"), (1, "C") })
        {
            int[] sel = [.. cand.Where(k => other[k] == gi)];
            if (sel.Length == 0) continue;
            var r = ReadGroup(g, sel, crops, hi);
            for (int q = 0; q < sel.Length; q++)
            {
                int k = sel[q];
                if (r[q].Text.Length > 0 && r[q].Conf >= outp[k]!.Conf + Route.GarbGain && PyText.Any(r[q].Text, c => PyUnicode.IsAlpha(c) && c >= 0x0530))
                {
                    outp[k] = r[q];
                    src[k] = g;
                }
            }
        }
    }
}
