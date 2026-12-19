using System.Buffers;
using NanoOcr.Imaging;
using NanoOcr.Onnx;

namespace NanoOcr.Routing;

// Ported from PicoOCR (pico/ in this repository, Apache-2.0): pico/src/PicoOcr/Pipeline/PageType.cs. The model, pagetype.onnx,
// is PicoOCR's own (MobileNetV3-Small fine-tuned on permissively licensed pages; tools/pagetype in that repository is its
// specification and lists every training source); Routing/Assets/README.md has its hash and credit.

/// <summary>What a page looks like, as <see cref="PageTypeModel"/> sees it.</summary>
public enum PageType
{
    /// <summary>Printed text: paragraphs, headings, lists, columns — scanned or rendered.</summary>
    Printed,

    /// <summary>Printed, but dominated by tables or forms: invoices, budgets, specifications, questionnaires.</summary>
    Table,

    /// <summary>Mostly handwriting: notes, letters, filled-in pages.</summary>
    Handwritten,

    /// <summary>A camera photo: a scene, a sign, a receipt or a page photographed rather than scanned.</summary>
    Photo,
}

/// <summary>The page-type model's verdict on one page.</summary>
/// <param name="Type">The most likely type.</param>
/// <param name="Probabilities">One probability per <see cref="PageType"/>, in enum order.</param>
public sealed record PageTypePrediction(PageType Type, float[] Probabilities)
{
    /// <summary>The probability of <see cref="Type"/>.</summary>
    public float Confidence => Probabilities[(int)Type];

    /// <summary>The probability of <paramref name="type"/>.</summary>
    public float this[PageType type] => Probabilities[(int)type];

    /// <summary>The prediction for model probabilities in <see cref="PageType"/> order (the first maximum wins, as
    /// <c>np.argmax</c>).</summary>
    public static PageTypePrediction FromProbabilities(float[] probabilities)
    {
        int best = 0;
        for (int i = 1; i < probabilities.Length; i++)
            if (probabilities[i] > probabilities[best]) best = i;
        return new((PageType)best, probabilities);
    }
}

/// <summary>
/// PicoOCR's page-type classifier: MobileNetV3-Small fine-tuned to tell printed, table, handwritten and photo pages
/// apart from the page image alone. Not part of Myna OCR; the model ships embedded in this library
/// (<c>Routing/Assets/pagetype.onnx</c>), and a <c>pagetype.onnx</c> in the model folder takes precedence.
/// One run is a 512×512 gray image through a 1.5M-parameter network: a few tens of milliseconds a page.
/// </summary>
public sealed class PageTypeModel
{
    /// <summary>The model's file name.</summary>
    public const string FileName = "pagetype.onnx";

    /// <summary>Side of the model's square input.</summary>
    public const int Side = 512;

    private const string Resource = "NanoOcr.pagetype.onnx";

    private readonly IModelSession _session;

    /// <summary>A classifier over <paramref name="session"/> (input <c>x</c> [1, 1, 512, 512], output four probabilities).</summary>
    public PageTypeModel(IModelSession session) => _session = session;

    /// <summary>
    /// The model in <paramref name="modelDir"/> through <paramref name="provider"/> when the folder has one, else the copy
    /// embedded in this library.
    /// </summary>
    public static PageTypeModel Load(ModelProvider provider, string? modelDir = null)
    {
        if (modelDir is not null && provider.Exists(Path.Combine(modelDir, FileName)))
            return new PageTypeModel(provider.Open(Path.Combine(modelDir, FileName)));
        return new PageTypeModel(new EmbeddedSession());
    }

    /// <summary>
    /// The model input (<c>pagetype_input.model_input</c>): the page's long side scaled to <paramref name="side"/> with
    /// INTER_AREA, top-left on a white square, as <c>gray / 255</c>.
    /// </summary>
    public static float[] Input(GrayImage gray, int side = Side)
    {
        var result = new float[side * side];
        Input(gray, side, result);
        return result;
    }

    private static void Input(GrayImage gray, int side, float[] result)
    {
        int h = gray.Height, w = gray.Width;
        double s = (double)side / System.Math.Max(h, w);
        int sw = (int)System.Math.Max(1, Pipeline.Py.Round(w * s)), sh = (int)System.Math.Max(1, Pipeline.Py.Round(h * s));
        GrayImage small = Cv.Resize(gray, sw, sh, Interpolation.Area);
        result.AsSpan(0, side * side).Fill(1f);
        int rows = System.Math.Min(sh, side), cols = System.Math.Min(sw, side);
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < cols; x++)
                result[y * side + x] = small.Pixels[y * sw + x] / 255f;
    }

    /// <summary>Classifies an upright page.</summary>
    public PageTypePrediction Predict(GrayImage gray)
    {
        float[] input = ArrayPool<float>.Shared.Rent(Side * Side);
        try
        {
            Input(gray, Side, input);
            Tensor x = Tensor.FromFloats(input, 1, 1, Side, Side);
            Tensor[] outs = _session.Run(null, new Dictionary<string, Tensor> { ["x"] = x });
            float[] p = outs[0].ToFloatArray();
            foreach (Tensor t in outs) t.Release();
            return PageTypePrediction.FromProbabilities(p);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(input);
        }
    }

    /// <summary>The embedded model, run by this library's interpreter.</summary>
    private sealed class EmbeddedSession : IModelSession
    {
        private static readonly Lazy<InferenceSession> Shared = new(() =>
        {
            using Stream s = typeof(PageTypeModel).Assembly.GetManifestResourceStream(Resource)
                             ?? throw new InvalidOperationException($"{Resource} is not embedded");
            return new InferenceSession(OnnxModel.Load(s));
        });

        public string Name => FileName;
        public IReadOnlyList<string> InputNames => Shared.Value.InputNames;
        public IReadOnlyList<string> OutputNames => Shared.Value.OutputNames;
        public Tensor[] Run(IReadOnlyList<string>? outputs, IReadOnlyDictionary<string, Tensor> feeds) => Shared.Value.Run(feeds);
    }
}
