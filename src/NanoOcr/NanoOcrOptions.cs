using NanoOcr.Markdown;
using NanoOcr.Onnx;

namespace NanoOcr;

/// <summary>
/// Settings of a <see cref="NanoOCR"/> (and of a <see cref="Converter"/> built from them). Configuration is code: the
/// library reads no environment variables. The reading follows the Python pipeline (<c>myna_ocr</c> 1.0.0) with the
/// released model folder except where <see cref="Tuning"/> departs from it for speed (<see cref="Reference"/> turns that
/// off); the switches that are not Python's are off by default unless stated.
/// </summary>
public sealed class NanoOcrOptions
{
    /// <summary>
    /// The model folder (the released <c>greasebird/myna-ocr</c> files, as <c>nano-ocr download</c> writes them). Null:
    /// the models embedded in the <c>NanoOCR.Models</c> package when it is referenced (extracted once to
    /// <see cref="ModelCacheDir"/>), otherwise an error that says how to get them.
    /// </summary>
    public string? ModelDir { get; set; }

    /// <summary>Where the embedded models are extracted (null: <c>%LOCALAPPDATA%/NanoOCR/models</c>, or the temp
    /// folder when there is none).</summary>
    public string? ModelCacheDir { get; set; }

    /// <summary>Threads the model kernels use per page (0: every core).</summary>
    public int Threads { get; set; } = Environment.ProcessorCount;

    /// <summary>
    /// Read formulas (default on, Python's behaviour): MathV1 formula detection and reading on scans and image areas (with
    /// the display proposer and the inline pass after layout) and GlyphTree on the PDF text layer. Off, the formula models
    /// are not loaded and the page is read exactly as the Python pipeline reads it with <c>formdet.onnx</c>,
    /// <c>mathenc.onnx</c>, <c>mathdec.onnx</c> and <c>glyphtree_mt.onnx</c> absent from the model folder: formulas come
    /// out as the recognizer's plain text.
    /// </summary>
    public bool Math { get; set; } = true;

    /// <summary>
    /// Classify each page as printed / table / handwritten / photo with PicoOCR's page-type model
    /// (<see cref="Routing.PageTypeModel"/>, on the upright page) and keep the verdict on <see cref="Page.Type"/>, for
    /// <see cref="Routing.PageClassifier"/>. Off by default, so
    /// plain OCR pays nothing for it. <see cref="Routing.PageRouter{TOutput}"/> routes on it.
    /// </summary>
    public bool ClassifyPages { get; set; }

    /// <summary>
    /// Keep each page's image (a PDF page as rendered, an image frame as read) on <see cref="Page.Image"/>, for a
    /// <see cref="Routing.PageRouter{TOutput}"/> route that sends the page to another engine.
    /// </summary>
    public bool KeepImages { get; set; }

    /// <summary>
    /// Not in Python: when a scanned page read upright leaves a large inked region with no lines on it (a table printed a
    /// quarter turn beside upright text), probe that region a quarter turn each way and, when one direction reads clearly
    /// better, read it in that frame and add its lines and blocks (<c>Converter.Sideways</c> has the thresholds). On by
    /// default: it changes none of the 20 corpus pages (it does not even probe one) and, of the 51-page OmniDocBench
    /// sample, only the page with a sideways table, which it reads.
    /// </summary>
    public bool SidewaysFallback { get; set; } = true;

    /// <summary>
    /// Not in Python: read the structure of each table NanoOCR finds with PaddleOCR's SLANet_plus (Apache-2.0; the converted
    /// model ships in <c>NanoOCR.Models</c>) and fill its cells with NanoOCR's own text (<see cref="Tables.SlaNetTables"/>):
    /// SLANet gives rows, columns, spans and a box per cell, NanoOCR still decides what is a table and reads every word. A
    /// gate keeps NanoOCR's own table where SLANet's leaves clearly more cells empty or has fewer columns than a complete
    /// NanoOCR table. Off by default; off, nothing is loaded and every page is read exactly as before.
    /// </summary>
    public bool SlaNet { get; set; }

    /// <summary>The SLANet_plus model file (null: <c>slanet_plus.onnx</c> in the model folder, else the copy in the
    /// <c>NanoOCR.Models</c> package). Read only with <see cref="SlaNet"/> on.</summary>
    public string? SlaNetModel { get; set; }

    /// <summary>
    /// Not in Python: record what the table stages measured about each table (recognition confidence, WordGraph's table
    /// and edge probabilities, NanoOCR's table against SLANet's, fragments, ruling lines) on <see cref="Block.TableEvidence"/>
    /// and <see cref="Page.TableEvidence"/>, for <see cref="Routing.TableEscalation"/> (which tables PaddleOCR-VL should
    /// re-read). Costs no model run; off by default, and the reading is the same either way.
    /// </summary>
    public bool TableQuality { get; set; }

    /// <summary>The markdown flavour and the document-level passes (title, heading levels, tables across pages).</summary>
    public MarkdownOptions Markdown { get; set; } = MarkdownOptions.Default;

    /// <summary>Keep page headers, footers and page numbers (<c>page_furniture</c>) in the markdown (PicoOCR's
    /// <c>--keep-furniture</c>). The HTML and JSON always keep them, as in Python.</summary>
    public bool KeepFurniture { get; set; }

    /// <summary>Resolution assumed for an image that declares none (0: unknown, 200 for point sizes, as in Python).</summary>
    public double Dpi { get; set; }

    /// <summary>
    /// Read every page exactly as the Python pipeline reads it: <see cref="ReadingTuning.Python"/> in place of
    /// <see cref="Tuning"/>. (The other switches that are not Python's, such as <see cref="SidewaysFallback"/>, keep their
    /// own settings.)
    /// </summary>
    public bool Reference { get; set; }

    /// <summary>The settings where the reading departs from Python's to read faster (<see cref="ReadingTuning.Default"/>);
    /// ignored when <see cref="Reference"/> is set.</summary>
    public ReadingTuning Tuning { get; set; } = ReadingTuning.Default;

    /// <summary>The tuning in effect: <see cref="ReadingTuning.Python"/> when <see cref="Reference"/> is set.</summary>
    public ReadingTuning EffectiveTuning => Reference ? ReadingTuning.Python : Tuning;

    /// <summary>Where models come from (null: this library's ONNX interpreter over <see cref="ModelDir"/>).</summary>
    public ModelProvider? Provider { get; set; }

    /// <summary>A shallow copy.</summary>
    public NanoOcrOptions Clone() => (NanoOcrOptions)MemberwiseClone();
}
