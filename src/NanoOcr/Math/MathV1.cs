using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using NanoOcr.Imaging;
using NanoOcr.Onnx;
using NanoOcr.Pipeline;

namespace NanoOcr;

/// <summary>A formula region found by <see cref="MathV1.Detect"/>: page pixels, the peak's score, class 0 display / 1 inline.</summary>
public readonly record struct FormulaBox(double X0, double Y0, double X1, double Y1, double Score, int Cls);

/// <summary>What <see cref="MathV1.Read"/> returns: the LaTeX, the mean token probability (0: never trusted), the tokens.</summary>
public readonly record struct MathV1Read(string Latex, double Conf, List<string> Tokens);

/// <summary>
/// Port of <c>mathv1.py</c>: scanned math, a formula-region detector (<c>formdet.onnx</c>) and a crop reader
/// (<c>mathenc.onnx</c> + the autoregressive <c>mathdec.onnx</c>). Defaults of the module's switches: SYNTAX on
/// (braces, <c>\left</c> / <c>\right</c>, environments kept balanced while decoding), LOOPSTOP off, MAXW 768, BGNORM off.
/// </summary>
public sealed class MathV1
{
    private const int MaxW = 768;

    private readonly IModelSession _det, _enc, _dec;
    private readonly string[] _vocab;
    private readonly int _layers, _heads, _dh, _maxLen, _long;
    private readonly int _iOpen = -1, _iClose = -1, _iLeft = -1, _iRight = -1;
    private readonly Dictionary<string, int> _iEnd = new(StringComparer.Ordinal);
    private readonly HashSet<int> _endIds;

    /// <summary>Reads a crop's ink (Python: the <c>ink_map</c> argument, <c>crop.ink_map</c>): uint8 grey -> float32 ink,
    /// row-major, the crop's shape.</summary>
    public delegate float[] InkMap(GrayImage gray);

    /// <summary><c>MathV1(folder, threads)</c>.</summary>
    public MathV1(ModelProvider provider, string folder)
    {
        _det = provider.Open(Path.Combine(folder, "formdet.onnx"));
        _enc = provider.Open(Path.Combine(folder, "mathenc.onnx"));
        _dec = provider.Open(Path.Combine(folder, "mathdec.onnx"));
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(folder, "mathv1.json")));
        JsonElement cfg = doc.RootElement;
        _vocab = [.. cfg.GetProperty("vocab").EnumerateArray().Select(e => e.GetString()!)];
        _layers = cfg.GetProperty("dec_layers").GetInt32();
        _heads = cfg.GetProperty("heads").GetInt32();
        int d = cfg.GetProperty("d").GetInt32();
        _dh = d / _heads;
        _maxLen = System.Math.Min(160, cfg.GetProperty("max_len").GetInt32() - 1);
        _long = cfg.TryGetProperty("detector_long_side", out JsonElement ls) ? ls.GetInt32() : 896;
        var ix = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i < _vocab.Length; i++) ix[_vocab[i]] = i;   // the last index of a repeated token, as the dict
        if (ix.TryGetValue("{", out int v)) _iOpen = v;
        if (ix.TryGetValue("}", out v)) _iClose = v;
        if (ix.TryGetValue(@"\left", out v)) _iLeft = v;
        if (ix.TryGetValue(@"\right", out v)) _iRight = v;
        foreach (var (t, i) in ix)
            if (t.StartsWith(@"\end{", StringComparison.Ordinal)) _iEnd[t[5..^1]] = i;
        _endIds = [.. _iEnd.Values];
        // Python iterates i_end in the dict's insertion order (the vocabulary's first-occurrence order); the mask is
        // order-independent, so a plain dictionary suffices.
    }

    /// <summary>The reader's vocabulary (<c>cfg["vocab"]</c>).</summary>
    public IReadOnlyList<string> Vocab => _vocab;

    // ------------------------------------------------------------------ detector

    private static double Iou(in FormulaBox a, in FormulaBox b)
    {
        double iw = System.Math.Min(a.X1, b.X1) - System.Math.Max(a.X0, b.X0), ih = System.Math.Min(a.Y1, b.Y1) - System.Math.Max(a.Y0, b.Y0);
        if (iw <= 0 || ih <= 0) return 0.0;
        return iw * ih / ((a.X1 - a.X0) * (a.Y1 - a.Y0) + (b.X1 - b.X0) * (b.Y1 - b.Y0) - iw * ih);
    }

    /// <summary>
    /// <c>mathv1.decode</c>: heat [C, h, w] probabilities, box [4, h, w] -> boxes (per-class 3x3 peaks at or above the class's
    /// threshold, per-class NMS), in detector pixels.
    /// </summary>
    public static List<FormulaBox> Decode(float[] heat, float[] box, int c, int h, int w, IReadOnlyList<double> thr, int stride = 8, double nms = 0.5)
    {
        var outp = new List<FormulaBox>();
        int hw = h * w;
        for (int k = 0; k < c; k++)
        {
            float t = (float)thr[k];   // NEP 50: heat[c] >= thr[c] compares in float32
            ReadOnlySpan<float> hm = heat.AsSpan(k * hw, hw);
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    float v = hm[y * w + x];
                    float mx = 0f;   // the zero padding
                    for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        int yy = y + dy, xx = x + dx;
                        float q = yy >= 0 && yy < h && xx >= 0 && xx < w ? hm[yy * w + xx] : 0f;
                        mx = float.IsNaN(mx) || float.IsNaN(q) ? float.NaN : MathF.Max(mx, q);
                    }

                    if (!(v >= mx && v >= t)) continue;
                    double ox = box[0 * hw + y * w + x], oy = box[1 * hw + y * w + x], lw = box[2 * hw + y * w + x], lh = box[3 * hw + y * w + x];
                    double cx = (x + ox) * stride, cy = (y + oy) * stride;
                    double bw = System.Math.Exp(lw) * stride, bh = System.Math.Exp(lh) * stride;
                    outp.Add(new FormulaBox(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, v, k));
                }
            }
        }

        var keep = new List<FormulaBox>();
        foreach (FormulaBox z in outp.OrderBy(z => -z.Score))
        {
            bool ok = true;
            foreach (FormulaBox q in keep)
                if (q.Cls == z.Cls && !(Iou(z, q) < nms)) { ok = false; break; }
            if (ok) keep.Add(z);
        }

        return keep;
    }

    /// <summary>The detector's input for a page (<c>x</c> of <see cref="Detect"/>): ink = 1 - gray / 255 at the long side,
    /// zero-padded to a multiple of 32. -> (x [1, 1, H, W], scale).</summary>
    public (Tensor X, double Scale) DetectorInput(GrayImage gray)
    {
        int h0 = gray.Height, w0 = gray.Width;
        double s = (double)_long / System.Math.Max(h0, w0);
        int rw = (int)System.Math.Max(1, Py.Round(w0 * s)), rh = (int)System.Math.Max(1, Py.Round(h0 * s));
        byte[] g2 = PilBilinear.Resize(gray.Pixels, w0, h0, rw, rh);
        int hh = (rh + 31) / 32 * 32, ww = (rw + 31) / 32 * 32;
        var x = new float[hh * ww];
        for (int y = 0; y < rh; y++)
        for (int c = 0; c < rw; c++)
            x[y * ww + c] = 1f - g2[y * rw + c] / 255f;
        return (Tensor.FromFloats(x, 1, 1, hh, ww), s);
    }

    /// <summary><c>MathV1.detect(gray, thr, nms)</c>: formula regions in page pixels.</summary>
    public List<FormulaBox> Detect(GrayImage gray, double thrDisplay = 0.2, double thrInline = 2.0, double nms = 0.5)
    {
        var (x, s) = DetectorInput(gray);
        Tensor[] o = _det.Run(["heat", "box"], new Dictionary<string, Tensor> { ["x"] = x });
        int c = o[0].Shape[1], h = o[0].Shape[2], w = o[0].Shape[3];
        float[] heat = o[0].ToFloatArray();
        float[] bx = o[1].ToFloatArray();
        foreach (Tensor t in o) t.Release();
        // heat = 1 / (1 + np.exp(-hl[0])) in float32
        for (int i = 0; i < heat.Length; i++) heat[i] = 1f / (1f + NpExp.Exp(-heat[i]));
        List<FormulaBox> boxes = Decode(heat, bx, c, h, w, c == 2 ? [thrDisplay, thrInline] : Enumerable.Repeat(thrDisplay, c).ToArray(), 8, nms);
        return [.. boxes.Select(z => new FormulaBox(z.X0 / s, z.Y0 / s, z.X1 / s, z.Y1 / s, z.Score, z.Cls))];
    }

    // ------------------------------------------------------------------ reader

    /// <summary><c>MathV1.to_input(ink)</c>: the reader's input [1, 1, Ht, W32] and the key-column mask [1, W32 / 8].</summary>
    public static (Tensor X, bool[] Wm, int Ht, int W32) ToInput(float[] ink, int hh, int ww)
    {
        int ht = ww / (double)System.Math.Max(hh, 1) < 2.5 ? 128 : 80;
        int wt = (int)System.Math.Max(16, Py.Round(ww * (double)ht / hh));
        int ht2 = ht;
        if (wt > MaxW)
        {
            ht2 = (int)System.Math.Max(16, Py.Round(ht * (double)MaxW / wt));
            wt = MaxW;
        }

        var u8 = new byte[hh * ww];
        for (int i = 0; i < u8.Length; i++) u8[i] = (byte)(int)(ink[i] * 255f);   // (ink * 255).astype(np.uint8)
        byte[] im = PilBilinear.Resize(u8, ww, hh, wt, ht2);
        int top = ht2 < ht ? (ht - ht2) / 2 : 0;
        int w32 = (wt + 31) / 32 * 32;
        var x = new float[ht * w32];
        for (int y = 0; y < ht2; y++)
        for (int c = 0; c < wt; c++)
            x[(top + y) * w32 + c] = im[y * wt + c] / 255f;
        var wm = new bool[w32 / 8];
        for (int i = 0; i < (wt + 7) / 8; i++) wm[i] = true;
        return (Tensor.FromFloats(x, 1, 1, ht, w32), wm, ht, w32);
    }

    /// <summary><c>MathV1._mask</c>: closers only for the innermost open item.</summary>
    private void Mask(double[] z, List<string> stack)
    {
        string? top = stack.Count > 0 ? stack[^1] : null;
        if (top != "{" && _iClose >= 0) z[_iClose] = double.NegativeInfinity;
        if (top != "left" && _iRight >= 0) z[_iRight] = double.NegativeInfinity;
        foreach (var (name, i) in _iEnd)
            if (top != "env:" + name) z[i] = double.NegativeInfinity;
    }

    /// <summary><c>MathV1._push</c>.</summary>
    private void Push(int tok, List<string> stack)
    {
        if (tok == _iOpen) stack.Add("{");
        else if (tok == _iLeft) stack.Add("left");
        else if (tok == _iClose || tok == _iRight || _endIds.Contains(tok))
        {
            if (stack.Count > 0) stack.RemoveAt(stack.Count - 1);
        }
        else
        {
            string t = _vocab[tok];
            if (t.StartsWith(@"\begin{", StringComparison.Ordinal)) stack.Add("env:" + t[7..^1]);
        }
    }

    /// <summary><c>MathV1._close</c>: the closers of everything still open.</summary>
    private static List<string> Close(List<string> stack)
    {
        var tail = new List<string>();
        for (int i = stack.Count - 1; i >= 0; i--)
        {
            string it = stack[i];
            if (it == "{") tail.Add("}");
            else if (it == "left") tail.AddRange([@"\right", "."]);
            else tail.Add(@"\end{" + it[4..] + "}");
        }

        return tail;
    }

    /// <summary><c>MathV1.read(gray_crop, ink_map)</c>: -> (latex, mean token probability, tokens).</summary>
    public MathV1Read Read(GrayImage grayCrop, InkMap inkMap)
    {
        float[] ink = inkMap(grayCrop);
        var (x, wm, ht, w32) = ToInput(ink, grayCrop.Height, grayCrop.Width);
        Tensor[] enc = _enc.Run(["ck", "cv"], new Dictionary<string, Tensor> { ["x"] = x });
        Tensor ck = enc[0], cv = enc[1];
        int hrows = ht / 8, cols = w32 / 8;
        var mm = new float[hrows * cols];
        for (int r = 0; r < hrows; r++)
        for (int c = 0; c < cols; c++)
            mm[r * cols + c] = (wm[c] ? 0f : 1f) * -1e4f;
        Tensor mmask = Tensor.FromFloats(mm, 1, 1, 1, mm.Length);
        Tensor past = Tensor.FromFloats([], _layers, 2, 1, _heads, 0, _dh);
        long tok = 1;
        var outp = new List<int>();
        var lp = new List<double>();
        var stack = new List<string>();
        bool eos = false;
        try
        {
            for (int t = 0; t < _maxLen; t++)
            {
                var feeds = new Dictionary<string, Tensor>
                {
                    ["tok"] = Tensor.FromLongs([tok], 1, 1), ["step"] = Tensor.FromLongs([t], 1), ["past"] = past,
                    ["ck"] = ck, ["cv"] = cv, ["mmask"] = mmask,
                };
                Tensor[] o = _dec.Run(["logits", "next_past"], feeds);
                past.Release();
                past = o[1];
                ReadOnlySpan<float> lg = o[0].Floats;
                var z = new double[lg.Length];
                double mx = double.NegativeInfinity;
                for (int i = 0; i < z.Length; i++)
                {
                    z[i] = lg[i];
                    mx = System.Math.Max(mx, z[i]);   // z.max() (NaN propagates)
                }

                o[0].Release();
                for (int i = 0; i < z.Length; i++) z[i] = System.Math.Exp(z[i] - mx);
                double sum = PyDouble.PairwiseSum(z);
                for (int i = 0; i < z.Length; i++) z[i] /= sum;
                var zm = (double[])z.Clone();
                Mask(zm, stack);
                int k = Py.ArgMax(zm);
                tok = k;
                lp.Add(z[k]);   // the unmasked probability: a forced closer lowers the confidence
                if (k == 2) { eos = true; break; }
                outp.Add(k);
                Push(k, stack);
            }
        }
        finally
        {
            past.Release();
            ck.Release();
            cv.Release();
        }

        List<string> toks = [.. outp.Select(i => _vocab[i])];
        if (!eos) return new MathV1Read(Detokenize(toks), 0.0, toks);   // no <eos> within max_len: never trusted
        if (stack.Count > 0) toks.AddRange(Close(stack));
        return new MathV1Read(Detokenize(toks), lp.Count > 0 ? PyDouble.Mean(lp.ToArray()) : 0.0, toks);
    }

    private static readonly Regex CmdTok = new(@"^\\[A-Za-z]+$", RegexOptions.CultureInvariant);

    /// <summary><c>mathv1.detokenize</c>: tokens joined, with a space where a command would run into a letter.</summary>
    public static string Detokenize(IReadOnlyList<string> toks)
    {
        var parts = new List<string>();
        foreach (string t in toks)
        {
            if (parts.Count > 0 && CmdTok.IsMatch(parts[^1]) && t.Length > 0
                && Core.PyUnicode.IsAlpha(MathRead.FirstCodePoint(t)))
                parts.Add(" ");
            parts.Add(t);
        }

        return string.Concat(parts);
    }

    // ------------------------------------------------------------------ math_content

    private static readonly Regex Wrap = new(
        @"\\(operatorname\*?|text|textrm|textit|textbf|mathrm|mathit|mathbf|mathsf|mathtt|mathfrak|mathcal|mathbb|boldsymbol|bm)\s*\{([^{}]*)\}",
        RegexOptions.CultureInvariant);
    private static readonly Regex Strong = new(@"\\(frac|dfrac|sqrt|int|iint|oint|sum|prod|lim|begin)\b", RegexOptions.CultureInvariant);
    private static readonly Regex Script = new(@"[_^]\s*\{[^{}]*\}", RegexOptions.CultureInvariant);
    private static readonly Regex Command = new(@"\\[A-Za-z]+", RegexOptions.CultureInvariant);
    private static readonly Regex Letters = new(@"[A-Za-z]+", RegexOptions.CultureInvariant);
    private static readonly Regex Operator = new(@"[=<>+*/^_|]", RegexOptions.CultureInvariant);

    /// <summary><c>mathv1.CONF_FLOOR</c>.</summary>
    public const double ConfFloor = 0.70;

    /// <summary><c>mathv1.math_content</c>: false for a read that is a title / running header / text line.</summary>
    public static bool MathContent(string latex)
    {
        if (Strong.IsMatch(latex)) return true;
        string s = latex;
        for (int i = 0; i < 3; i++) s = Wrap.Replace(s, " $2 ");
        s = Script.Replace(s, " ^ ");
        int nCmds = Command.Matches(s).Count;
        string s2 = Command.Replace(s, " ");
        var runs = Letters.Matches(s2).Select(m => m.Length).ToList();
        int l = runs.Sum(), wsum = runs.Where(r => r >= 3).Sum();
        if (wsum >= 4 && wsum >= 0.5 * l) return false;
        if (Operator.IsMatch(s2) || nCmds > 0) return true;
        return l > 0 && runs.Where(r => r >= 2).Sum() < 0.7 * l;
    }
}
