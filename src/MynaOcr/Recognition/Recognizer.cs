using System.Text.Json;
using MynaOcr.Core;
using MynaOcr.Pipeline;
using MynaOcr.Onnx;

namespace MynaOcr;

/// <summary>One line's reading: Python's <c>(text, conf, xs)</c> tuple (xs: character x positions in crop columns).</summary>
public sealed record class Reading(string Text, double Conf, List<double> Xs);

/// <summary>A line's top-k scores (<c>topv</c> / <c>topi</c> [T, K] of the recognizer's top-k export).</summary>
public sealed class TopK(float[] values, long[] indices, int t, int k)
{
    /// <summary>Frames (the batch's padded frame count, as <c>len(topi)</c>).</summary>
    public int T { get; } = t;

    /// <summary>Classes per frame.</summary>
    public int K { get; } = k;

    /// <summary><c>topv[t, i]</c> as a Python float.</summary>
    public double Value(int t, int i) => values[t * K + i];

    /// <summary><c>topi[t, i]</c>.</summary>
    public long Index(int t, int i) => indices[t * K + i];
}

/// <summary>Port of <c>recognize.py</c>'s module constants.</summary>
public static class Recognize
{
    /// <summary><c>recognize.BATCH</c>: lines per batch.</summary>
    public const int Batch = 8;
    /// <summary><c>recognize.BATCH_PIXELS</c>: padded pixels per batch (counted at 32 rows).</summary>
    public const int BatchPixels = 32 * 1200;
    /// <summary><c>recognize.WIDTH_MULTIPLE</c>.</summary>
    public const int WidthMultiple = 8;
    /// <summary><c>recognize.STYLE_DEFAULT</c>: the FiLM reader's style when none is given (1: manuscript).</summary>
    public const float StyleDefault = 1.0f;

    internal static readonly string[] PlainOutputs = ["ids", "conf", "lengths"];
    internal static readonly string[] TopkOutputs = ["ids", "conf", "lengths", "blank", "topv", "topi"];
    // ISOLATE (MYNA_LINE_ISOLATE) is 0 by default: isolated_batches is not ported.
}

/// <summary>
/// Port of <c>recognize.py: Recognizer</c>: batches of ink-map line crops -> (text, confidence, character x positions)
/// per line, with the optional passes over the top-k export (lexicon rescoring, CJK character LM, Hangul repair).
/// The pooled-feature outputs for the handwriting gate (<c>want_pooled</c>) are not ported: the released folder has no
/// <c>hw_gate.npz</c>, so nothing asks for them.
/// </summary>
public sealed class Recognizer
{
    private readonly ModelProvider _models;
    private readonly string _onnxPath;
    private IModelSession? _sess;
    private string? _topkPath;
    private IModelSession? _sessTopkOpen;
    private HashSet<string>? _inputs;
    private IModelSession? _inputsOf;

    /// <summary><c>Recognizer(onnx_path, meta_path, threads)</c>; models are opened through <paramref name="models"/>.</summary>
    public Recognizer(ModelProvider models, string onnxPath, string metaPath)
    {
        _models = models;
        if (!models.ModelExists(onnxPath))
        {
            string name = Path.GetFileName(onnxPath);
            int at = name.IndexOf("rec", StringComparison.Ordinal);
            string tk = Path.Combine(Path.GetDirectoryName(onnxPath) ?? "",
                at < 0 ? name : name[..at] + "rec_topk" + name[(at + 3)..]);
            if (models.ModelExists(tk)) onnxPath = tk;
        }

        _onnxPath = onnxPath;
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(metaPath));
        JsonElement meta = doc.RootElement;
        JsonElement v = meta.GetProperty("vocab");
        using JsonDocument? inner = v.ValueKind == JsonValueKind.String ? JsonDocument.Parse(v.GetString()!) : null;
        if (inner is not null) v = inner.RootElement;
        Chars = [.. v.GetProperty("chars").EnumerateArray().Select(e => e.GetString()!)];
        Blank = v.TryGetProperty("blank", out JsonElement b) ? b.GetInt32() : 0;
        RecHeight = meta.TryGetProperty("rec_height", out JsonElement rh) ? rh.GetInt32() : 32;
        ClassesV1 = meta.TryGetProperty("labels", out JsonElement lb) && lb.ValueKind == JsonValueKind.String && lb.GetString() == "classes-v1";
        Visual = meta.TryGetProperty("order", out JsonElement od) && od.ValueKind == JsonValueKind.String && od.GetString() == "visual";
        bool fontbox = meta.TryGetProperty("geometry", out JsonElement g) && g.ValueKind == JsonValueKind.String && g.GetString() == "fontbox";
        HScale = fontbox && meta.TryGetProperty("h_scale", out JsonElement hs) ? hs.GetDouble() : 1.0;
        Dy = fontbox && meta.TryGetProperty("dy", out JsonElement dy) ? dy.GetDouble() : 0.0;
    }

    /// <summary><c>chars</c>: class k (1-based) is <c>Chars[k - 1]</c>.</summary>
    public IReadOnlyList<string> Chars { get; }

    /// <summary><c>blank</c>.</summary>
    public int Blank { get; }

    /// <summary><c>rec_height</c>: crop rows the model was trained on.</summary>
    public int RecHeight { get; }

    /// <summary><c>classes_v1</c>: labels in class form (Hangul jamo, RTL visual order).</summary>
    public bool ClassesV1 { get; }

    /// <summary><c>visual</c>: Indic vowel signs emitted where drawn.</summary>
    public bool Visual { get; }

    /// <summary><c>h_scale</c>, <c>dy</c>: the font-box line geometry.</summary>
    public double HScale { get; }

    /// <inheritdoc cref="HScale"/>
    public double Dy { get; }

    /// <summary><c>lex</c>.</summary>
    public Lexicon? Lex { get; private set; }

    /// <summary><c>clm</c>.</summary>
    public CharLM? Clm { get; private set; }

    /// <summary><c>hg</c>.</summary>
    public Hangul.Repair? Hg { get; private set; }

    /// <summary><c>recognize.BATCH</c>: lines per model call (<see cref="ReadingTuning.RecognizerBatch"/>).</summary>
    public int BatchLines { get; set; } = Recognize.Batch;

    /// <summary><c>recognize.BATCH_PIXELS / 32</c>: padded width per model call (<see cref="ReadingTuning.RecognizerBatchWidth"/>).</summary>
    public int BatchWidth { get; set; } = Recognize.BatchPixels / 32;

    /// <summary><c>next_style</c>: per-crop FiLM style for the next call (consumed once), or null.</summary>
    public IReadOnlyList<float>? NextStyle { get; set; }

    /// <summary>The plain model this recognizer runs when no top-k pass is enabled (<c>_onnx_path</c>).</summary>
    internal string OnnxPath => _onnxPath;

    private IModelSession Sess => _sess ??= _models.Open(_onnxPath);

    // sess_topk, opened on first use (Python opens it in enable_*; nothing observable depends on when)
    private IModelSession? SessTopk => _topkPath is null ? null : _sessTopkOpen ??= _models.Open(_topkPath);

    private void SetTopk(string path)
    {
        if (_topkPath != path) _sessTopkOpen = null;
        _topkPath = path;
    }

    /// <summary><c>Recognizer.line_geometry</c>: a detector line (centre points [n, 2] flattened, float32) in this model's geometry.</summary>
    public (float[] Centre, double H) LineGeometry(float[] centre, double h)
    {
        if (HScale == 1.0 && Dy == 0.0) return (centre, h);
        double h2 = h * HScale;
        var c = (float[])centre.Clone();
        float add = (float)(Dy * h2);   // NEP 50: the Python float meets a float32 array as float32
        for (int i = 1; i < c.Length; i += 2) c[i] += add;
        return (c, h2);
    }

    /// <summary><c>enable_charlm</c>: CJK look-alike correction and Hangul repair from the top-k model's scores.</summary>
    public void EnableCharLM(string topkOnnx, string lmPath)
    {
        SetTopk(topkOnnx);
        Clm = new CharLM(lmPath, Chars);
        Hg = new Hangul.Repair(Chars);   // hangul.ON (MYNA_HANGUL) is on by default
    }

    /// <summary><c>enable_lexicon</c>: lexicon rescoring of lines with an out-of-vocabulary word.</summary>
    public void EnableLexicon(string topkOnnx, string lexPath, string script = "latin")
    {
        SetTopk(topkOnnx);
        Lex = new Lexicon(lexPath, Chars, script);
    }

    /// <summary><c>Recognizer.__call__(crops)</c>: (text, mean confidence, character x positions) per crop.</summary>
    public List<Reading> Read(IReadOnlyList<InkCrop> crops)
    {
        if (crops.Count == 0) return [];
        var outp = new Reading[crops.Count];
        var topk = new LexInput?[crops.Count];
        IReadOnlyList<float>? style = NextStyle;
        NextStyle = null;
        int[] order = [.. Enumerable.Range(0, crops.Count).OrderBy(i => crops[i].Width)];
        var batches = new List<int[]>();
        int i0 = 0;
        while (i0 < order.Length)
        {
            int j = i0 + 1;
            while (j < order.Length && j - i0 < BatchLines && crops[order[j]].Width * (j - i0 + 1) <= BatchWidth)
                j++;
            batches.Add(order[i0..j]);
            i0 = j;
        }

        // the batches are independent: run at once, each with its share of the threads (each batch's arithmetic is the
        // same whichever thread runs it)
        IModelSession sess = Lex is not null || Clm is not null ? SessTopk! : Sess;   // opened before the batches run
        if (_inputsOf != sess)
        {
            _inputs = [.. sess.InputNames];
            _inputsOf = sess;
        }

        bool hasStyle = _inputs!.Contains("style");
        Parallelism.Jobs([.. batches.Select(b => (double)b.Length * crops[b[^1]].Width)], bi =>
        {
            int[] ids = batches[bi];
            var res = Run(sess, hasStyle, [.. ids.Select(k => crops[k])], style is null ? null : [.. ids.Select(k => style[k])]);
            for (int q = 0; q < ids.Length; q++) (outp[ids[q]], topk[ids[q]]) = res[q];
        });

        if (Lex is not null) LexPass(outp, topk);
        return [.. outp];
    }

    private sealed record LexInput(float[] Blank, TopK Top, int N, double Fw);

    /// <summary><c>Recognizer._text</c>: emitted classes in drawing order -> (text, xs) in logical order.</summary>
    private (string Text, List<double> Xs) Text(List<string> seq, List<double> xs)
    {
        if (Visual && seq.Count > 0) (seq, xs) = Labels.ToLogical(seq, xs);
        if (ClassesV1) return Labels.FromClassesAligned(seq, xs);
        return (string.Concat(seq), xs);
    }

    /// <summary><c>Recognizer._run</c>: one batch (padded to its widest crop, rounded up to WIDTH_MULTIPLE).</summary>
    private List<(Reading, LexInput?)> Run(IModelSession sess, bool hasStyle, List<InkCrop> crops, float[]? style)
    {
        int w = crops.Max(c => c.Width);
        w = (int)(Math.Ceiling(w / (double)Recognize.WidthMultiple) * Recognize.WidthMultiple);
        int rows = crops[0].Height;
        Tensor x = Tensor.Float([crops.Count, 1, rows, w], clear: true);
        Span<float> xs = x.Floats;
        var widths = new long[crops.Count];
        for (int i = 0; i < crops.Count; i++)
        {
            InkCrop c = crops[i];
            widths[i] = c.Width;
            for (int r = 0; r < rows; r++) c.Row(r).CopyTo(xs.Slice((i * rows + r) * w, c.Width));
        }

        var feed = new Dictionary<string, Tensor> { ["x"] = x, ["widths"] = Tensor.FromLongs(widths, crops.Count) };
        Lexicon? lex = Lex;
        CharLM? clm = Clm;
        string[] names = lex is not null || clm is not null ? Recognize.TopkOutputs : Recognize.PlainOutputs;
        if (hasStyle)
        {
            var st = new float[crops.Count];
            for (int i = 0; i < st.Length; i++) st[i] = style is not null ? style[i] : Recognize.StyleDefault;
            feed["style"] = Tensor.FromFloats(st, crops.Count);
        }

        Tensor[] o = sess.Run(names, feed);
        x.Release();
        try
        {
            return Decode(crops.Count, w, o, names.Length == 6, lex, clm);
        }
        finally
        {
            foreach (Tensor t in o) t.Release();
        }
    }

    private List<(Reading, LexInput?)> Decode(int count, int w, Tensor[] o, bool topk, Lexicon? lex, CharLM? clm)
    {
        Tensor ids = o[0], conf = o[1], lengths = o[2];
        int T = ids.Shape[1];
        double fw = w / (double)Math.Max(T, 1);
        long[] idv = ids.ToLongArray();
        float[] confv = conf.Floats.ToArray();
        long[] lenv = lengths.ToLongArray();
        int K = topk ? o[4].Shape[2] : 0;
        var res = new List<(Reading, LexInput?)>(count);
        int nch = Chars.Count;
        for (int b = 0; b < count; b++)
        {
            int n = (int)Math.Min(lenv[b], T);
            var seq = new List<string>();
            var cs = new List<double>();
            var xs = new List<double>();
            var fr = new List<int>();
            for (int t = 0; t < n; t++)   // the greedy CTC collapse (CTC_NP's vectorised form gives the same)
            {
                long k = idv[b * T + t];
                if (k == Blank || (t > 0 && k == idv[b * T + t - 1])) continue;
                seq.Add(k > 0 && k <= nch ? Chars[(int)k - 1] : "");
                cs.Add(confv[b * T + t]);
                xs.Add((t + 0.5) * fw);
                fr.Add(t);
            }

            TopK? top = topk ? new TopK(o[4].Floats.Slice(b * T * K, T * K).ToArray(), o[5].Longs.Slice(b * T * K, T * K).ToArray(), T, K) : null;
            if (clm is not null && seq.Count > 0)
            {
                (seq, _) = clm.Fix(seq, cs, fr, top!);
                if (Hg is not null) (seq, cs, xs, fr) = Hg.Fix(seq, cs, xs, fr, top!);
            }

            string emitted = string.Concat(seq);
            List<double> xs0 = xs;
            var (text, xt) = Text(seq, xs);
            List<double>? csText = cs;
            if (text != emitted)
            {
                var at = new Dictionary<double, double>();
                for (int q = 0; q < Math.Min(xs0.Count, cs.Count); q++) at[xs0[q]] = cs[q];
                var l = new List<double>(xt.Count);
                bool missing = false;
                foreach (double xv in xt)
                {
                    if (at.TryGetValue(xv, out double cv)) l.Add(cv);
                    else missing = true;
                }

                csText = missing || xt.Count != PyText.Len(text) ? null : l;
            }

            LexInput? tk = null;
            if (lex is not null && text.Length > 0 && lex.LineNeeds(text, csText))
                tk = new LexInput(o[3].Floats.Slice(b * T, T).ToArray(), top!, n, fw);
            double mean = cs.Count > 0 ? PyDouble.Mean((ReadOnlySpan<double>)System.Runtime.InteropServices.CollectionsMarshal.AsSpan(cs)) : 0.0;
            res.Add((new Reading(text, mean, xt), tk));
        }

        return res;
    }

    /// <summary><c>Recognizer._lex_pass</c>: lines with top-k scores get the lexicon's rescoring where it changes them.</summary>
    private void LexPass(Reading[] outp, LexInput?[] topk)
    {
        for (int k = 0; k < topk.Length; k++)
        {
            if (topk[k] is not { } tk) continue;
            var (labels, changed) = Lex!.Fix(tk.Blank, tk.Top, tk.N);
            if (!changed) continue;
            var seq = labels.Select(l => Chars[l.Class - 1]).ToList();
            var xs = labels.Select(l => (l.Frame + 0.5) * tk.Fw).ToList();
            var (text, xt) = Text(seq, xs);
            outp[k] = new Reading(text, outp[k].Conf, xt);
        }
    }
}
