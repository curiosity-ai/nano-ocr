using NanoOcr.Imaging;
using NanoOcr.Onnx;
using NanoOcr.Pipeline;

namespace NanoOcr.Tables;

/// <summary>One table structure read by <see cref="SlaNet"/>: the structure tokens (HTML pieces), one box per cell
/// (x0, y0, x1, y1 in the crop's pixels, in token order) and the mean probability of the tokens.</summary>
public sealed record SlaNetStructure(IReadOnlyList<string> Tokens, IReadOnlyList<float[]> Boxes, float Score)
{
    /// <summary>The structure was cut off by the decoder's length limit (<see cref="SlaNet.MaxTokens"/>).</summary>
    public bool Truncated => Tokens.Count >= SlaNet.MaxTokens;

    /// <summary>Each kept token's probability (<see cref="Score"/> is their mean). Not PaddleX's: read by the table-quality
    /// signals.</summary>
    public IReadOnlyList<float> TokenScores { get; init; } = [];
}

/// <summary>
/// PaddleOCR's SLANet_plus table-structure model (Apache-2.0, <c>PaddlePaddle/SLANet_plus</c>) as PaddleX 3.x runs it.
/// Port of the prototype <c>tools/slanet/slanet.py</c> (<c>preprocess</c>, <c>decode</c>, <c>SLANet</c>), which reproduces
/// PaddleX's <c>TablePredictor.process</c> (ResizeByLong 488 with cv2 INTER_LINEAR, ImageNet normalisation on the BGR
/// channels in order, a 488×488 zero pad) and <c>TableLabelDecode</c> (<c>merge_no_span_structure</c>). The model is the
/// paddle2onnx export made loadable by <c>tools/slanet/fix_onnx.py</c>; its decoder is an ONNX <c>Loop</c>, which this
/// library's interpreter runs (<c>ControlFlow.BindLoop</c>).
/// </summary>
public sealed class SlaNet
{
    /// <summary>The converted model's file name (in the model folder or the <c>NanoOCR.Models</c> package).</summary>
    public const string FileName = "slanet_plus.onnx";

    /// <summary>Side of the square input (<c>MAX_LEN</c>).</summary>
    public const int MaxLen = 488;

    /// <summary><c>MAX_TOKENS</c>: the export decodes at most 501 steps; a structure this long was cut off.</summary>
    public const int MaxTokens = 499;

    /// <summary><c>CHARS</c>: <c>"sos"</c>, the model's character dictionary with <c>&lt;td&gt;</c> removed and
    /// <c>&lt;td&gt;&lt;/td&gt;</c> appended (merge_no_span_structure), <c>"eos"</c>.</summary>
    public static readonly string[] Chars = BuildChars();

    private static readonly int End = Chars.Length - 1;
    private static readonly float[] Mean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] Std = [0.229f, 0.224f, 0.225f];

    private readonly IModelSession _session;

    /// <summary>A reader over <paramref name="session"/> (input <c>x</c> [1, 3, 488, 488]; outputs the cell boxes
    /// [1, T, 8] and the structure probabilities [1, T, 50]).</summary>
    public SlaNet(IModelSession session) => _session = session;

    /// <summary>The model at <paramref name="path"/> through <paramref name="provider"/>.</summary>
    public SlaNet(ModelProvider provider, string path)
        : this(provider.Open(path))
    {
    }

    /// <summary>The model from a stream (the <c>NanoOCR.Models</c> package's copy), run by this library's interpreter.</summary>
    public static SlaNet Load(Stream model) => new(new StreamSession(new InferenceSession(OnnxModel.Load(model))));

    private sealed class StreamSession(InferenceSession s) : IModelSession
    {
        public string Name => FileName;
        public IReadOnlyList<string> InputNames => s.InputNames;
        public IReadOnlyList<string> OutputNames => s.OutputNames;
        public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds) => s.Run(feeds);
    }

    private static string[] BuildChars()
    {
        List<string> c = ["<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td>", "<td", ">", "</td>"];
        for (int k = 2; k <= 20; k++) c.Add($" colspan=\"{k}\"");
        for (int k = 2; k <= 20; k++) c.Add($" rowspan=\"{k}\"");
        c.Add("<td></td>");
        c.Remove("<td>");
        return ["sos", .. c, "eos"];
    }

    /// <summary>
    /// <c>preprocess</c>: the gray crop as the model input [1, 3, 488, 488] (the gray plane stacked as B, G, R; the long
    /// side scaled to 488 with cv2 INTER_LINEAR at <c>round(side · 488 / long)</c>, unless that is the size already;
    /// <c>(v · float32(1/255) − mean) / std</c> per channel in float32; zero padding right and below).
    /// </summary>
    public static Tensor Preprocess(GrayImage gray)
    {
        int h = gray.Height, w = gray.Width;
        double s = (double)MaxLen / System.Math.Max(h, w);
        int rh = (int)Py.Round(h * s), rw = (int)Py.Round(w * s);
        GrayImage img = (rw, rh) == (w, h) ? gray : Cv.Resize(gray, rw, rh, Interpolation.Linear);
        Tensor x = Tensor.Float([1, 3, MaxLen, MaxLen], clear: true);
        Span<float> d = x.Floats;
        const float inv = (float)(1.0 / 255);
        Span<float> lut = stackalloc float[256 * 3];
        for (int c = 0; c < 3; c++)
            for (int v = 0; v < 256; v++)
                lut[c * 256 + v] = ((float)v * inv - Mean[c]) / Std[c];
        for (int c = 0; c < 3; c++)
        {
            ReadOnlySpan<float> l = lut.Slice(c * 256, 256);
            for (int y = 0; y < rh; y++)
            {
                ReadOnlySpan<byte> row = img.Pixels.AsSpan(y * rw, rw);
                Span<float> o = d.Slice((c * MaxLen + y) * MaxLen, rw);
                for (int i = 0; i < rw; i++) o[i] = l[row[i]];
            }
        }

        return x;
    }

    /// <summary>The model's raw outputs for an input from <see cref="Preprocess"/>: the cell boxes [1, T, 8] and the
    /// structure probabilities [1, T, 50]. The caller owns them.</summary>
    public (Tensor Loc, Tensor Probs) Raw(Tensor x)
    {
        Tensor[] r = _session.Run(null, new Dictionary<string, Tensor>(StringComparer.Ordinal) { [_session.InputNames[0]] = x });
        return (r[0], r[1]);
    }

    /// <summary><c>SLANet.__call__</c>: the structure of a gray crop.</summary>
    public SlaNetStructure Read(GrayImage crop)
    {
        Tensor x = Preprocess(crop);
        try
        {
            var (loc, probs) = Raw(x);
            try
            {
                return Decode(loc.Floats, probs.Floats, loc.Shape[1], probs.Shape[2], crop.Width, crop.Height);
            }
            finally
            {
                loc.Release();
                probs.Release();
            }
        }
        finally
        {
            x.Release();
        }
    }

    /// <summary>
    /// <c>decode</c> (PaddleX <c>TableLabelDecode</c>): tokens by argmax until <c>eos</c> (after the first step);
    /// <c>sos</c> / <c>eos</c> skipped; a cell token's box is its 8 coordinates times 488 / ratio in float32, truncated
    /// to int, as (min x, min y, max x, max y).
    /// </summary>
    public static SlaNetStructure Decode(ReadOnlySpan<float> loc, ReadOnlySpan<float> probs, int steps, int classes, int ow, int oh)
    {
        double ratio = System.Math.Min((double)MaxLen / ow, (double)MaxLen / oh);
        float sw = (float)(MaxLen / ratio), sh = sw;
        var toks = new List<string>();
        var boxes = new List<float[]>();
        var sc = new List<float>();
        Span<int> b = stackalloc int[8];
        for (int t = 0; t < steps; t++)
        {
            ReadOnlySpan<float> p = probs.Slice(t * classes, classes);
            int c = 0;
            for (int k = 1; k < classes; k++)
                if (p[k] > p[c]) c = k;
            if (t > 0 && c == End) break;
            if (c == 0 || c == End) continue;
            string tok = Chars[c];
            if (tok is "<td>" or "<td" or "<td></td>")
            {
                ReadOnlySpan<float> l = loc.Slice(t * 8, 8);
                for (int k = 0; k < 8; k++) b[k] = (int)(l[k] * ((k & 1) == 0 ? sh : sw));
                boxes.Add([
                    System.Math.Min(System.Math.Min(b[0], b[2]), System.Math.Min(b[4], b[6])),
                    System.Math.Min(System.Math.Min(b[1], b[3]), System.Math.Min(b[5], b[7])),
                    System.Math.Max(System.Math.Max(b[0], b[2]), System.Math.Max(b[4], b[6])),
                    System.Math.Max(System.Math.Max(b[1], b[3]), System.Math.Max(b[5], b[7])),
                ]);
            }

            toks.Add(tok);
            sc.Add(p[c]);
        }

        return new SlaNetStructure(toks, boxes, sc.Count > 0 ? Py.Mean(sc.ToArray()) : 0f) { TokenScores = sc };
    }
}
