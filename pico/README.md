# PicoOCR

[![NuGet](https://img.shields.io/nuget/v/PicoOCR.svg?label=PicoOCR)](https://www.nuget.org/packages/PicoOCR/) [![Downloads](https://img.shields.io/nuget/dt/PicoOCR.svg?label=downloads)](https://www.nuget.org/packages/PicoOCR/) [![NuGet](https://img.shields.io/nuget/v/PicoOCR.Cli.svg?label=PicoOCR.Cli)](https://www.nuget.org/packages/PicoOCR.Cli/)

PicoOCR is a pure C# port of [Indra OCR](https://github.com/datalab-to/indra) (Datalab's 1M-parameter CPU
OCR pipeline): line detection, CTC line recognition, reading order, layout classes and markdown,
plus the PDF text layer, Chinese routing and the optional LaTeX math reader.

PicoOCR was published as NanoOCR until 26.12. That name now belongs to the C# port of Myna OCR in the same
repository ([NanoOCR](https://github.com/curiosity-ai/nano-ocr#readme)), whose code and model weights are all
Apache-2.0. PicoOCR's weights are not: see [License](#license); its packages ask you to accept both licences.

- **No ONNX Runtime, no OpenCV, no Python.** The ten Indra models run on this library's own ONNX
  interpreter and SIMD kernels (`System.Numerics.Tensors`, `Vector<T>`, AVX2 gathers); the image
  operations the pipeline needs are bit-exact ports of OpenCV's.
- **Models embedded.** The `v3.1` model set (det, rec, rec_cjk, script, order, orient and the four
  math models, 38 MB) is compiled into `PicoOcr.dll` — no download, no model folder — along with
  PicoOCR's own page-type model for [routing](#routing-pages) (MobileNetV3-Small, 6 MB).
- **Validated layer by layer.** Every node output of every model matches ONNX Runtime, every image
  operation matches OpenCV byte for byte, and every pipeline stage matches the Python reference
  — down to identical markdown on the test corpus (see [Validation](#validation)).
- SkiaSharp decodes images; [X-Ray.Pdf](https://www.nuget.org/packages/X-Ray.Pdf/) (C#) renders PDFs and reads their
  text layer, with the text page of PDFium, which the Python original uses, ported on top; multi-page TIFF (including CCITT G3/G4 fax) is decoded in-library.

The original Python implementation, [Indra OCR](https://github.com/datalab-to/indra), is the normative specification.

## Install

| Package | | |
| --- | --- | --- |
| [`PicoOCR`](https://www.nuget.org/packages/PicoOCR/) | [![NuGet](https://img.shields.io/nuget/v/PicoOCR.svg?label=)](https://www.nuget.org/packages/PicoOCR/) | the library, models embedded: `dotnet add package PicoOCR` |
| [`PicoOCR.Cli`](https://www.nuget.org/packages/PicoOCR.Cli/) | [![NuGet](https://img.shields.io/nuget/v/PicoOCR.Cli.svg?label=)](https://www.nuget.org/packages/PicoOCR.Cli/) | the `pico-ocr` command: `dotnet tool install -g PicoOCR.Cli` |

.NET 11, Windows, Linux and macOS (SkiaSharp native assets for all three come with the
library package). The tool is published per platform — `win-x64`, `win-arm64`, `linux-x64`,
`linux-arm64`, `linux-musl-x64`, `linux-musl-arm64`, `osx-x64`, `osx-arm64` — and `dotnet tool
install` (.NET 11 SDK) downloads only the one for your machine. Versions are CalVer (`yy.M.build`), published from `main` by
[`.devops/azure-pipelines.yml`](https://github.com/curiosity-ai/nano-ocr/blob/main/.devops/azure-pipelines.yml).

## Quick start

```csharp
using PicoOcr;

using var ocr = new PicoOCR();                 // embedded models, all cores
foreach (OcrResult res in ocr.Predict("paper.pdf"))
{
    res.Print();                                 // lines with boxes and confidences
    res.SaveToMarkdown("output");                // output/paper_0.md
    res.SaveToJson("output");                    // output/paper_0.json
    Console.WriteLine(res.Markdown);
}
```

The API follows PaddleOCR's: `Predict` returns one result per page, and each result exposes the
PaddleOCR fields alongside Indra's own.

| PaddleOCR | PicoOCR |
| --- | --- |
| `PaddleOCR(...)` | `new PicoOCR(new PicoOcrOptions { ... })` |
| `ocr.predict(input)` | `ocr.Predict(path)` — a file or a directory; also `Predict(byte[])`, `Predict(SKBitmap)`, `Predict(GrayImage)` |
| `ocr.ocr(img)` (2.x) | `ocr.Ocr(path)` — per page, `(corner points, (text, score))` |
| `res["rec_texts"]`, `rec_scores`, `rec_boxes`, `dt_polys` | `res.RecTexts`, `RecScores`, `RecBoxes`, `DtPolys` |
| `res.print()`, `save_to_json`, `save_to_markdown`, `save_to_img` | `res.Print()`, `SaveToJson`, `SaveToMarkdown`, `SaveToImg` |
| `use_doc_orientation_classify` | `PicoOcrOptions.UseDocOrientationClassify` |
| — | `res.Markdown`, `res.Blocks` (labelled layout blocks in reading order), `res.Page` (everything) |

Many files on many cores (the counterpart of Python's `convert_many`): pages run one per core,
each single-threaded, results in input order.

```csharp
foreach (var (path, pages, error) in ocr.PredictMany(files, cores: 8))
{
    if (error is not null) { Console.Error.WriteLine(error.Message); continue; }
    foreach (OcrResult page in pages!) { /* ... */ }
}
```

### Options

`PicoOcrOptions` carries the arguments of Python's `indra_ocr.load`:

| Option | Default | Meaning |
| --- | --- | --- |
| `Mode` | `Auto` | `Auto`: the PDF text layer where it passes the checks, OCR elsewhere. `Ocr`: never read the layer. `Text`: use it even when the checks fail |
| `Dpi` | 200 | PDF render resolution (pages over 100 MP render lower) |
| `PdfOrder` | true | keep the PDF content order when it is coherent |
| `ImageOcr` | true | on text-layer pages, OCR text inside images |
| `Furniture` | false | keep page headers and footers in the markdown |
| `Math` | false | read math as LaTeX (`$...$`); slower on math pages |
| `Threads` | all cores | kernel threads for one page |
| `ModelDir` | embedded | a folder laid out like the Hugging Face repository instead |
| `KeepImages` | false | keep page images on the results (for `SaveToImg`) |
| `ClassifyPages` | false | run the page-type model on every page (`Page.Type`), for [routing](#routing-pages); a few tens of ms a page |
| `Fusion` | true | run the models with element-wise nodes fused into the convolutions; false runs the graphs as written (same results, slower) |
| `Markdown` | `MarkdownOptions.Default` | the markdown flavour and the document-level passes (see [Markdown](#markdown)) |

Everything is configured in code (or, for `pico-ocr`, with command-line arguments: `pico-ocr --help`);
nothing reads environment variables.

Stage-level access is public too: `PicoOcrEngine` (the port of `OrtOCR`: `Detect`, `Recognize`,
`Upright`, `Assemble`, …), `DocumentConverter`, `PicoOcr.Onnx.InferenceSession` (run any of the
models, or another ONNX file using the same operators), and the OpenCV ports in `PicoOcr.Imaging`.

## Command line

`src/PicoOcr.Cli` builds `pico-ocr` (on NuGet as the `PicoOCR.Cli` tool), with the Python `indra-ocr` command's options:

```shell
pico-ocr paper.pdf                       # markdown to stdout
pico-ocr *.pdf --out results/            # one .md per input
pico-ocr scan.png --format json          # lines, boxes, layout blocks, confidences, timings
pico-ocr paper.pdf --mode ocr --timings  # ignore the text layer; timings on stderr
pico-ocr paper.pdf --math                # write math as LaTeX
pico-ocr scan.png --no-orientation       # the page is known to be upright
pico-ocr scan.png --no-fusion --gemm-256 # graphs as written, 256-bit kernels (A/B; same output)
pico-ocr scan.png --save-img out/        # draw blocks and lines over the page
pico-ocr paper.pdf --merge-tables --title-levels   # rejoin split tables, heading depth from the document
pico-ocr paper.pdf --md-style reference  # the Python original's markdown, byte for byte
pico-ocr classify *.pdf                  # each page's category and signals (see Routing pages)
pico-ocr bench page.png                  # warm stage timings, per-operator profile
```

## Output

Each page (`OcrResult.Page`) has `Lines` (box, text, confidence, in reading order), `Blocks`
(`Text`, `Section-Header`, `Page-Header`, `Page-Footer`, `List-Group`, `Table`, `Caption`,
`Footnote`, `Table-Of-Contents`, `Form`), `Markdown` (headings, paragraphs, lists, tables as HTML),
`Source` (`ocr`, `text`, `hybrid` or `error`), `Rotation`, `Skew`, `Timings` and `Note` — the
fields of the Python `Page`, and `ToJson()` writes the Python CLI's JSON layout.

### Markdown

By default the markdown is written the way PaddleOCR's document parser writes it (PaddleX's
`MarkdownConverter`, as [PaddleOcrSharp](https://github.com/curiosity-ai/PaddleOCR/tree/main/dotnet)
reproduces it), so the output of the two engines can be consumed the same way:

| | PaddleOCR style (default) | `--md-style reference` (the Python original) |
| --- | --- | --- |
| document title | `# Title` — the opening heading of the first page, when its text is ≥1.25× every other heading's | `## Title` |
| headings | depth from the numbering: `## Results`, `### 1. Introduction`, `#### 1.2.3 Detail` | `## ` always |
| tables | one line of HTML, every cell `<td>`, border and centring styles, after an empty line | `<table>`, one `<tr>` per line, header row in `<th>` |
| lists | items separated by a blank line | one item per line |
| captions | centred in a `<div>` | plain paragraph |

On the test corpus (`page_two_column.png`, `scanned.pdf`, `digital.pdf`, …) the default output is
byte-identical to PaddleOCR-VL 1.6's wherever the two read the same text. Two things stay PicoOCR's
own because they are content rather than format: inline math is `$…$` (PaddleOCR pads it to
`␣$ … $`, which not every renderer reads as math), and what each model reads.

`MarkdownOptions` (and the CLI flags) also carry PaddleOCR's document-level passes, ported onto
PicoOCR's layout blocks:

| Option | CLI | |
| --- | --- | --- |
| `Pretty` = false | `--plain` | PaddleOCR's plain variant: unstyled tables, captions as text |
| `MergeTables` | `--merge-tables` | rejoin a table split by a page break (`MergeTablesAcrossPages`): the last table of a page and the first of the next, with only page furniture or footnotes between, widths within 10%, and the same columns; a repeated header is dropped |
| `TitleLevels` | `--title-levels` | heading depth from the whole document (`AssignTitleLevels`): the numbering's depth, the numbering style's first appearance and the text size ranked among all headings, two of three deciding; section names (Abstract, References, …) are level one |
| `DocTitle` = false | `--no-doc-title` | never write the opening heading as the title |

With `MergeTables` or `TitleLevels`, `PicoOCR.Predict` returns a file's pages once its last page is
done. A caller driving `PicoOcrEngine` or `DocumentConverter` directly calls
`MarkdownDocument.Finish(pages, options)` on a document's pages for the same result.

## Routing pages

`PageRouter<TOutput>` reads each page with PicoOCR, sorts it into a `PageCategory` —
`PrintedText`, `TableOrComplex`, `Handwritten`, `Photo` or `Mixed` — and hands it to the
recognizer registered for that category, falling back to a default. It is generic on the output,
so PicoOCR's own reading and other engines (PaddleOCR-VL, Florence-2, …) can share it through a
conversion of their results:

```csharp
using var pico = new PicoOCR(new PicoOcrOptions { ClassifyPages = true, KeepImages = true });
var router = new PageRouter<string>(pico)
    .When(PageCategory.PrintedText, page => page.Ocr.Markdown)          // PicoOCR's reading is the answer
    .When(PageCategory.Photo, page => SceneText(page))                  // a scene-text reader
    .When(c => c.Signals.Tables > 2, page => VlMarkdown(page))          // predicates refine; first match wins
    .Otherwise(page => VlMarkdown(page));                               // tables, handwriting, Mixed

foreach (RoutedResult<string> r in router.Route("scans/batch.pdf"))
    Console.WriteLine($"page {r.Page.PageIndex + 1}: {r.Page.Category} ({r.Page.Classification.Reason})");
```

A recognizer gets a `RoutedPage`: PicoOCR's `OcrResult` (the page image on it when `KeepImages`
is on), the input path and page index (or the bytes, for `Route(byte[])`), and the
classification. Asynchronous recognizers (`(page, ct) => ValueTask<T>`) go through the same
`When`/`Otherwise`, with `RouteAsync` returning an `IAsyncEnumerable`. Routes are tried in the
order they were added; with no `Otherwise`, a page no route takes throws.

### How a page is classified

With `ClassifyPages` on, every page also goes through **the page-type model**: MobileNetV3-Small
(ImageNet weights) fine-tuned to tell printed, table, handwritten and photo pages apart from the
upright page image, 512×512 gray, a few tens of milliseconds a page, embedded like the Indra
models. `PageClassifier` takes its verdict and checks it against PicoOCR's reading:

| Model says | Category |
| --- | --- |
| anything, below 0.4 confidence | `Mixed` |
| printed, but PicoOCR read it with low confidence (mean < 0.85, or ≥35% of lines unread) | `Mixed` — a degraded scan, an unusual script |
| printed / table / handwritten / photo | `PrintedText` / `TableOrComplex` / `Handwritten` / `Photo` |
| handwritten or photo, on a PDF text-layer page | the reading rules below: a text layer was read exactly |

On 610 held-out pages — none of them in the training data: real 1990s office scans (RVL-CDIP),
handwritten pages (IAM, RVL-CDIP) and photos (COCO-Text, Total-Text, CORD receipts) — with
printed pages meant for PicoOCR, tables and handwriting for a VLM, and photos for a scene-text
reader:

| | reading rules alone | page-type model + reading check |
| --- | --- | --- |
| pages that reach the right engine | 42.5% | **83.1%** (threshold tuned on these pages) |
| pages left to the fallback (`Mixed`) | 28.7% | 5.9% |
| photos recognised | 0 of 240 | **240 of 240** |
| handwritten pages sent to PicoOCR | 8 of 45 | **0 of 45** |

Its weak spot is the oldest scans: of 200 fax-quality printed RVL-CDIP pages, 54% go to PicoOCR
and 30% are taken for tables — sent to the VLM, which costs time rather than accuracy. Clean and
born-digital pages are its home ground. The model costs 22-31 ms a page (one to four threads, the
1700×2200 test page).

The model, its data (all permissively licensed: DocLayNet, PubLayNet, FATURA2, NoTeS-Bank, GNHK,
COCO-Text, Total-Text, CORD, and rendered office pages) and how to retrain it are in
[`tools/pagetype`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/tools/pagetype/README.md).

### Without the model

With `ClassifyPages` off (the default — plain OCR pays nothing for it), `PageClassifier` decides
from the reading PicoOCR already made, at no cost beyond reading the page:

| Category | Rule (every figure relative to the page, so independent of resolution) |
| --- | --- |
| `Mixed` | fewer than 3 lines, or a failed page |
| `Handwritten` | most lines unread (≥45% below 0.6 confidence, mean < 0.75) — the recognizer is trained on print — **and** written large (median line ≥1.2% of the page height) or in long strokes (≥8% of lines wider than a quarter of the page); never a PDF text layer |
| `Mixed` | mostly unread, in small type: degraded print, a fax, noise |
| `TableOrComplex` | ≥25% of the lines in the order model's `Table` or `Form` blocks |
| `Mixed` | printed, but mean confidence < 0.85 or ≥35% of lines unread |
| `PrintedText` | everything else |

The rules cannot recognise a photo, and they miss neat handwriting that the recognizer reads with
fair confidence. The thresholds are `PageClassifierOptions` (`UseModel = false` forces the rules);
a classifier of your own plugs in through `new PageRouter<T>(pico, result => …)`, and
`pico-ocr classify` (`--no-model` for the rules alone) prints the model's probabilities and every
signal per page for tuning on your own documents.

## Validation

Three layers of checks, each against the original implementation running in the same container
(Python 3.13, onnxruntime 1.29, OpenCV 5.0, pypdfium2 5.13). The fixtures are generated by the
scripts in [`tools/reference`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/tools/reference/README.md); they are hundreds of MB, so they are
produced on demand rather than committed, and the tests that need them skip when they are absent.

| Check | Scope | Result |
| --- | --- | --- |
| `LayerParityTests` | every node output of all 11 models (1,982 tensors, the page-type model's included) vs ONNX Runtime | all within tolerance (worst at 10% of it); CTC ids and lengths exact |
| `ImagingParityTests` | resize (linear, area, fast area), warpAffine 8-bit and float, connected components, PNG gray decode, TIFF in 7 compressions vs OpenCV | **byte-exact**, 54 cases |
| `PipelineParityTests` | orientation, deskewed page, boxes, per-line text/confidence/tokens, final pages; PDF renders and text layers; auto and OCR modes; math | upright pages byte-identical, boxes within 1e-4 px, every line and token identical, **markdown identical** on every page (in the reference style). The digital PDF is drawn by another renderer than Python's: same text and markdown, line boxes within 5 px |
| `UnitTests` | the Python package's own unit tests, ported | pass |

```shell
python tools/reference/make_test_documents.py tests/data/documents       # the corpus (committed)
python tools/reference/dump_layers.py   --models /path/to/indra-ocr        # per-layer fixtures
python tools/reference/dump_imaging.py                                     # OpenCV fixtures
python tools/reference/dump_pipeline.py --models /path/to/indra-ocr        # stage fixtures
dotnet test tests/PicoOcr.Tests
```

## Performance

On a 4-vCPU shared VM (Intel Xeon @ 2.10 GHz, AVX-512), the 1700×2200 test page, warm, best of 7,
measured interleaved with the Python pipeline in the same sitting (spreads of 10-40% between
samples are normal on this machine):

| | Python + ONNX Runtime 1.31 | C# |
| --- | --- | --- |
| one page, 1 thread | 281-290 ms | 214-230 ms |
| one page, 4 threads | 277-327 ms | 106-128 ms |
| allocation per warm page | — | 8 MiB, no GC |

The C# figures are two to three times as fast as this port was before its optimisation passes
(452-510 ms on one thread, 297-326 on four, same sitting). Single-threaded: 512-bit GEMM kernels, graph fusion (activation,
residual, squeeze-excite gate and sequence mask folded into the convolutions; the CTC head's
softmax peak fused with its convolution), rewritten depthwise and pooling kernels, a deskew search
that skips what it can prove is blank, vectorized OpenCV ports, and pooled buffers — with every
model output, image byte and markdown line unchanged. Multi-threaded, the recognizer's width
batches run concurrently with thread shares proportional to their size, and the deskew estimate
overlaps the orientation model. `pico-ocr bench page.png --threads 1` prints
a machine header (CPU, ISA, FMA and bandwidth ceilings, jitter) before its stage timings. Details,
and the experiments that did not pay, are in [`CLAUDE.md`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/CLAUDE.md).

## Layout of `pico/`

```
src/PicoOcr/             the library (NuGet: PicoOCR)
  Onnx/                  protobuf reader, InferenceSession, operator kernels
  Core/                  GEMM, parallelism
  Imaging/               OpenCV ports, SkiaSharp IO, TIFF/CCITT
  Pdf/                   PDFs through X-Ray.Pdf (the reading is shared with NanoOCR, ../src/NanoOcr/Pdf)
  Pipeline/              the Indra pipeline (one file per Python module)
  Models/Assets/         the embedded models (Indra's under OpenRAIL-M, see pico/MODEL_LICENSE; pagetype.onnx Apache-2.0)
  Routing/               PageClassifier and PageRouter
  PicoOCR.cs             the PaddleOCR-style API
src/PicoOcr.Cli/         pico-ocr (NuGet: PicoOCR.Cli, a .NET tool)
tests/PicoOcr.Tests/     parity and unit tests
tools/reference/         Python scripts that produce the reference fixtures
tools/pagetype/          training and evaluation of the page-type model
../.devops/              the Azure DevOps pipeline that publishes the packages (at the repository root, shared with NanoOCR)
```

## License

The code is Apache 2.0 ([`pico/LICENSE`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/LICENSE)). The model weights are Datalab's, under their modified
OpenRAIL-M license ([`pico/MODEL_LICENSE`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/MODEL_LICENSE)): free for research, personal use
and startups under $20M in funding or revenue, and not for use competing with Datalab's API.

The `PicoOCR` and `PicoOCR.Cli` packages carry both texts in one `LICENSE.txt` and require accepting it on install.
