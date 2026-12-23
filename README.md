# NanoOCR

[![NuGet](https://img.shields.io/nuget/v/NanoOCR.svg?label=NanoOCR)](https://www.nuget.org/packages/NanoOCR/) [![NuGet](https://img.shields.io/nuget/v/NanoOCR.Models.svg?label=NanoOCR.Models)](https://www.nuget.org/packages/NanoOCR.Models/) [![NuGet](https://img.shields.io/nuget/v/NanoOCR.Cli.svg?label=NanoOCR.Cli)](https://www.nuget.org/packages/NanoOCR.Cli/)

NanoOCR is a pure C# port of [Myna OCR](https://github.com/BevinV/myna-ocr) (the Python package `myna_ocr` 1.0.0):
PDFs (text layer, OCR of scans and image areas, hybrid pages) and images (PNG, JPEG, TIFF incl. multi-page, ...) to
reading-order HTML and JSON with boxes and PaddleOCR-style markdown, with layout, tables, math (text layer and scans),
26 scripts and strike / underline marks. It runs the released Myna OCR model folder
([`greasebird/myna-ocr`](https://huggingface.co/greasebird/myna-ocr), 21 models) with its own ONNX interpreter: no
ONNX Runtime, no OpenCV. [X-Ray.Pdf](https://www.nuget.org/packages/X-Ray.Pdf/) (C#) reads and draws PDFs, SkiaSharp decodes
images. The code is Apache-2.0 with a part from PDFium under BSD-3-Clause (NOTICE), the model weights Apache-2.0. Porting rules: [PORTING.md](https://github.com/curiosity-ai/nano-ocr/blob/main/PORTING.md).

Beyond the Python pipeline it writes PaddleOCR-style markdown (the format PicoOCR and the PaddleOCR-VL port write), can
skip formula reading, classifies pages with its page-type model for routing, reads tables printed a quarter turn on
scanned pages, and can give tables PaddleOCR's SLANet_plus structure.

Until 26.12 the name NanoOCR belonged to the C# port of Indra OCR, which is now
[PicoOCR](#picoocr) in [`pico/`](https://github.com/curiosity-ai/nano-ocr/tree/main/pico). The Myna OCR port was
published as MynaOCR before it took the name.

## Install

| Package | | |
| --- | --- | --- |
| [`NanoOCR`](https://www.nuget.org/packages/NanoOCR/) | [![NuGet](https://img.shields.io/nuget/v/NanoOCR.svg?label=)](https://www.nuget.org/packages/NanoOCR/) | the library (native: SkiaSharp only); .NET 11 |
| [`NanoOCR.Models`](https://www.nuget.org/packages/NanoOCR.Models/) | [![NuGet](https://img.shields.io/nuget/v/NanoOCR.Models.svg?label=)](https://www.nuget.org/packages/NanoOCR.Models/) | the released model folder (69 MB) and SLANet_plus (7.8 MB) embedded; reference it and no model folder or download is needed: `dotnet add package NanoOCR.Models` (brings `NanoOCR`) |
| [`NanoOCR.Cli`](https://www.nuget.org/packages/NanoOCR.Cli/) | [![NuGet](https://img.shields.io/nuget/v/NanoOCR.Cli.svg?label=)](https://www.nuget.org/packages/NanoOCR.Cli/) | the `nano-ocr` command, models built in: `dotnet tool install -g NanoOCR.Cli` (.NET 11) |

The tool is published per platform (`win-x64`, `win-arm64`, `linux-x64`, `linux-arm64`, `linux-musl-x64`,
`linux-musl-arm64`, `osx-x64`, `osx-arm64`) and `dotnet tool install` downloads only the one for your machine.
Versions are CalVer (`yy.M.build`), published from `main` by
[`.devops/azure-pipelines.yml`](https://github.com/curiosity-ai/nano-ocr/blob/main/.devops/azure-pipelines.yml).

### PDFs without PDFium

Until 26.12 the library read PDFs with PDFium, a native library, as the Python pipeline does. It now uses X-Ray.Pdf, so no
native PDF library is installed and no lock serialises PDFs. What changes for a caller:

- **.NET 11 only.** X-Ray.Pdf targets `net11.0`, so `NanoOCR` and `NanoOCR.Models` no longer have a `net10.0` build. This is a
  breaking change.
- The API is the same. `PdfDocument.Open`'s `freshLibrary` has no effect any more.
- The text layer is PDFium's, character for character on nearly every page (the spaces and line ends it adds, its order, its boxes):
  that part is a port of PDFium's `CPDF_TextPage`. It reads some text PDFium missed, such as vertical Japanese.
- Pages are drawn by another renderer, so a scan's pixels, and a line's confidence, differ slightly from Python's.
- Reading and drawing a page at 200 dpi takes longer: 28 ms instead of 15 for a page of text (medians over 200 pages of a textbook),
  135 ms instead of 90 for a scan (means over 120 pages), and more memory (peak 550-840 MB instead of 350-490 MB, flat over a scan of
  300 pages). Recognition dominates: 280 mixed PDFs, first three pages, took 241 s against 244 s with `ConvertMany` on four cores.

## Use

```csharp
using NanoOcr;

// models: the NanoOCR.Models package when referenced, or ModelDir = a model folder (`nano-ocr download` fetches one)
var ocr = new NanoOCR(new NanoOcrOptions { Threads = 4 });
foreach (OcrPage p in ocr.Convert("paper.pdf"))
{
    File.WriteAllText($"p{p.Index}.md", p.Markdown);   // PaddleOCR-style markdown
    File.WriteAllText($"p{p.Index}.html", p.Html);     // reading-order HTML (Python's)
    File.WriteAllText($"p{p.Index}.json", p.Json);     // export.page_json: blocks, lines, words, boxes in px / 0..1 / pt
}
```

Many files at once: `ConvertMany` reads several pages concurrently (one thread each when there are at least as many pages
as threads, converters sharing one set of model sessions), the pages of one PDF included. Every page reads exactly as `Convert` reads it; results come in input order.

```csharp
foreach (var (path, pages, error) in ocr.ConvertMany(files))
    if (pages is not null) File.WriteAllText(Path.ChangeExtension(path, ".md"), NanoOCR.MarkdownText(pages));
```

`OcrPage.Page` holds the segments and the blocks (label, box, reading order, table HTML). `NanoOCR.Converter` is the port
of `pipeline.Converter` (`Convert`, `PageFromPdf`, `PageFromImage`, `OcrSegments`, `Orient`, the model components). The
library reads no environment variables. `NanoOcrOptions` (configuration in code) holds what is not Python's:

| Option | Default | |
| --- | --- | --- |
| `ModelDir` / `ModelCacheDir` | null | the model folder; null: the embedded models, extracted once to `%LOCALAPPDATA%/NanoOCR/models/<hash>` (or `ModelCacheDir`); neither: an error that says how to get them |
| `Threads` | all cores | kernel threads per page (`ConvertMany`: pages at once) |
| `Reference` | false | read exactly as the Python pipeline reads (`ReadingTuning.Python`); `new Converter(models, threads)` sets it |
| `Tuning` | `ReadingTuning.Default` | where the reading departs from Python's to read faster (below); ignored with `Reference` |
| `Math` | true | false: no formula reading (MathV1 on scans, GlyphTree on the text layer); the page is read exactly as Python reads it with `formdet` / `mathenc` / `mathdec` / `glyphtree_mt` absent |
| `Markdown` | PaddleOCR style | `Pretty`, `DocTitle` (on), `TitleLevels`, `MergeTables` (off): PaddleOCR's `MarkdownConverter`, `AssignTitleLevels`, `MergeTablesAcrossPages` |
| `KeepFurniture` | false | keep headers, footers and page numbers in the markdown |
| `ClassifyPages` / `KeepImages` | false | PicoOCR's page-type model on each upright page (`Page.Type`), the page image on `Page.Image`, for `PageRouter` |
| `SidewaysFallback` | true | read a large unread inked region of a scanned page a quarter turn (below) |
| `SlaNet` / `SlaNetModel` | false / null | table structure from PaddleOCR's SLANet_plus, cells filled with NanoOCR's text (below); the model from `slanet_plus.onnx` in the model folder, else the `NanoOCR.Models` package, unless `SlaNetModel` names a file |
| `TableQuality` | false | record what the table stages measured about each table (`Block.TableEvidence`, `Page.TableEvidence`) for `TableEscalation` (below); runs no model, changes no output |

**Markdown.** `Output/Markdown` is PicoOCR's port of PaddleX's markdown (itself following PaddleOcrSharp). NanoOCR's labels
map onto PaddleOCR's: `heading` → `paragraph_title` (numbering decides the depth; the opening heading clearly larger than
the others → `doc_title`), `caption` → `table_title` (centred), `table` → one-line HTML table (every cell a `<td>`,
spans kept, PaddleOCR's styles), `equation` → display formula (`$$…$$`), `page_furniture` → header / footer (dropped
unless kept), everything else → text. Each block's text is the text the HTML shows (same joins, hyphenation, clean-up), so
the two say the same words in the same order; `MarkdownTests` checks that on every corpus page.

**Routing.** With `ClassifyPages`, `PageClassifier` sorts pages into printed / table / handwritten / photo / document
photo / mixed from the model's verdict checked against NanoOCR's reading, and `PageRouting` says which engine each category
should be read with when NanoOCR is the first reader (measured in `tools/routing/README.md`; word F1 against ground truth,
4 vCPU, seconds for the engine alone):

| category | engine | why |
| --- | --- | --- |
| `PrintedText` | NanoOCR | printed pages 0.944, the same as PaddleOCR-VL (28 s a page) |
| `TableOrComplex` | NanoOCR, `SlaNet` on | forms (FUNSD) 0.886 against PaddleOCR-VL's 0.877 at 36 s; `preferTableStructure` sends them to PaddleOCR-VL for its table structure (TEDS 0.95 against 0.44) |
| `Handwritten` | PaddleOCR-VL | IAM pages 0.859 against NanoOCR's 0.373 and Florence-2's 0.396 |
| `Mixed` | PaddleOCR-VL | read poorly by NanoOCR (confidence < 0.85, tables included) or an unsure verdict on a page NanoOCR could not read well: OmniDocBench pages below 0.85 read ~0.6 with NanoOCR, ~0.97 with PaddleOCR-VL |
| `DocumentPhoto` | PaddleOCR-VL | a photo with 10+ lines read at 0.7+: receipts (CORD) 0.890 against Florence-2's 0.749 |
| `Photo` | Florence-2 | scenes (Total-Text) 0.662 against 0.185 and 0.141 |

Over 174 pages with ground truth the routed reading scores a mean word F1 of 0.871 at 10.3 s a page, against 0.836 at
21.1 s for PicoOCR with the routes it was used with, and 0.804 at 41 s for PaddleOCR-VL on every page. `PageRouter<TOutput>`
hands each page to the recognizer registered for its category:

```csharp
var nano = new NanoOCR(new NanoOcrOptions { ClassifyPages = true, KeepImages = true, SlaNet = true });
var router = new PageRouter<string>(nano)
    .When(c => PageRouting.Recommend(c).Engine == OcrEngine.PaddleOcrVL, page => paddle.Parse(page.Image!))
    .When(c => PageRouting.Recommend(c).Engine == OcrEngine.Florence2, page => florence.Read(page.Image!))
    .Otherwise(page => page.Ocr.Markdown);
```

**Which tables to re-read.** NanoOCR's words on table pages are as good as PaddleOCR-VL's, its table structure is not
(TEDS ~0.5 against ~0.93), and `preferTableStructure` re-reads every `TableOrComplex` page. With `TableQuality` (and
`SlaNet`) on, `TableEscalation` scores each table instead: `Real` (is it a table: area, two rows or more) × `Wrong` (would
PaddleOCR-VL read it better by more than 0.1 TEDS: share of empty cells, spanning cells), plus a missed-table risk for
pages without a table block (ruled grids no table covers, lines WordGraph calls table, the page-type model's table
probability). Fitted on 115 OmniDocBench pages (`tools/tables/README.md`; table AUC 0.79 by page-grouped cross-validation
and on 40 held-out pages); on the pages routing keeps with NanoOCR, re-reading the pages whose risk reaches 0.6 recovers 72%
of the TEDS gain of re-reading every page at 48% of PaddleOCR-VL's time (TEDS 0.543 → 0.824), where re-reading every page
with a table recovers 70% at 74% and `preferTableStructure` 46% at 33%. It does not reach 70% at 30%: a third of the gain
is tables the layout missed, and a page costs a page. Off by default; nothing changes unless asked:

```csharp
var nano = new NanoOCR(new NanoOcrOptions { ClassifyPages = true, KeepImages = true, SlaNet = true, TableQuality = true });
var router = new PageRouter<string>(nano)
    .When(c => true, page => PageRouting.Recommend(page, TableEscalationOptions.Default).Engine switch
    {
        OcrEngine.PaddleOcrVL => paddle.Parse(page.Image!),
        OcrEngine.Florence2 => florence.Read(page.Image!),
        _ => page.Ocr.Markdown,
    });
// or per page: TableEscalation.Decide(ocrPage) -> Escalate, Tables (risk per table, with box), Regions, MissedTableRisk
```

**Sideways fallback.** NanoOCR turns a scanned page as a whole. A page with an upright running head and a table printed a
quarter turn is read upright, and the table comes out as noise. When the upright reading leaves a large inked region no
line covers (4% of the page's cells, a box of 15% of the page), the region is probed a quarter turn each way with
`orient`'s recognizer-confidence test; if one direction reads at 0.8 and 0.15 better than upright, the region is read and
laid out in that frame, its blocks mapped back and placed where the region sits, and the upright noise it covered dropped.
It changes none of the 20 corpus pages (replay proves it does not even probe one); on the 51-page OmniDocBench sample it
changes one page, the sideways table, which it reads (TEDS of the sample 0.557 → 0.577, English recall 0.944 → 0.982).

**Table structure (SLANet_plus).** With `SlaNet`, each table NanoOCR finds is also read by PaddleOCR's SLANet_plus
(Apache-2.0, converted to ONNX; `src/NanoOcr.Models/SlaNet/README.md`), which gives rows, columns, spans and a box per
cell; NanoOCR still decides what is a table and reads every word (`Tables/SlaNetTables.cs`, the port of the prototype in
`tools/slanet`). The block is cropped with half a line height of margin; its segments are cut into pieces at wide gaps;
lines of pieces are aligned to SLANet's rows by dynamic programming (its boxes drift vertically, its row order does not)
and each piece goes to the covering cell it overlaps most; rows left empty are dropped. A gate keeps NanoOCR's own table when
SLANet's leaves more than 10 points more cells empty, or has fewer columns than a NanoOCR table under 15% empty. Off by
default; off, nothing is loaded and every page is byte-identical to before. Measured with the OmniDocBench scorer (TEDS:
each annotated table against its best-matching predicted table; the data stays local):

| | sample, 51 pages: TEDS (17 tables) | TEDS-S | held-out, 40 pages: TEDS (65 tables) | TEDS-S |
| --- | --- | --- | --- | --- |
| PicoOCR | 0.392 | 0.466 | 0.428 | 0.512 |
| NanoOCR | 0.545 | 0.688 | 0.473 | 0.585 |
| NanoOCR, `SlaNet` | **0.585** | **0.718** | **0.486** | **0.602** |

Every text metric of the scorer (edit distance, body word F1, all-content F1 and recall, formulas) is identical with and
without it on both sets: the stage changes table HTML only. The sample is where the prototype's thresholds were chosen;
the held-out pages are the honest figure, and there the gain is small: large on textbooks, slides and reports, losses on
magazine, newspaper and book tables the gate does not catch (a 679-word table hits the decoder's 500-token limit; a
newspaper table read as one row).

Cost: the 54 OmniDocBench pages with a table (113 tables, 8,884 structure tokens), warm, `bench`, two interleaved rounds
on a shared 4-vCPU VM under load from other work (so rough): SLANet 14.4-15.2 s at 1 thread and 10.6-13.4 s at 4, about
130 ms and 95-120 ms a table, against 89-93 s and 83-90 s for the pages without it (+16% and +13-15% on pages that have
tables; a page without one pays nothing). A table costs the encoder (75-85 ms) and 0.6-0.9 ms per decoder step, up to
~400-470 ms at the 500-token limit; more threads barely help, because a step is ~80 small operators (its `Tanh` over the
attention features is ~30% of the loop, its small matrix products most of the rest).

## Speed

Two kinds of change made the library faster than the straight port. Those that leave every output byte-identical apply
in every mode: `ConvertMany` reads pages concurrently (converters sharing their model sessions), and within a page the
recognizer, router and refine batches run as concurrent jobs and the line crops in parallel; connected components by
runs, straightened strips without remap maps, a fused rules binarisation and a run-based rules opening (each pinned to
the operation it replaces by a test). The others depart from Python's reading and are `ReadingTuning` settings, off in
`Reference` mode:

| Setting | Python | Default | What it does |
| --- | --- | --- | --- |
| `HandwritingPageShare` | 0 (always) | 0.5 | the handwriting reader re-reads a page's L lines only when half of them read below `HandwritingPageConfidence` (0.9) |
| `LazyExpertRouter` | off | on | `router6.onnx` runs only when a line is read as W (outputs unchanged) |
| `HandwritingConfidence`, `HandwritingLexiconSkip`, `RecognizerBatch`, `RecognizerBatchWidth`, `MathCues` | Python's | Python's | measured and not adopted (below) |

The handwriting gate is what moves the reading. On print the reader re-read some 40 lines a page and replaced most of them
with the same text at a higher confidence; print pages have at most a third of their L lines below 0.9, handwritten ones
(the 20 test and validation pages of `ai-forever/school_notebooks_EN`) 87% or more.

Measured on a 4-vCPU VM shared with other work (so round to round spreads of 10-25%), the CLI over each page set with
`--html`, two interleaved rounds, wall time per page including start-up; PicoOCR's CLI with `--format md --cores N`:

| ms / page | OmniDocBench (51), 1 thread | 4 threads | bench pages (23), 1 thread | 4 threads |
| --- | --- | --- | --- | --- |
| before this work | 1806-1849 | 1270-1367 | 1373-1497 | 964-990 |
| `Reference` (Python's reading) | 1703-1740 | 480-666 | 1355-1410 | 419-431 |
| default | 1481-1556 | 432-527 | 1130-1207 | 355-372 |
| default, `Math = false` | 1283-1399 | 400-461 | 540-589 | 198-202 |
| PicoOCR | 548-564 | 177-229 | 286-314 | 91-95 |

At four threads most of the gain is `ConvertMany` (a page per thread). For one page on four threads (`--sequential`,
`bench`), the concurrency inside a page took 16 OmniDocBench pages without math, warm, from 774 to 394 ms a page (1 thread:
722); `ConvertMany` also starts the larger files of each window first, so that a newspaper page does not run alone at
the end (OmniDocBench, 4 threads: 503-531 -> 454-485 ms a page). What is left is mostly model arithmetic: on one thread the recognizers
(L, C and the W experts), the formula encoder and decoder on math pages, the detector, the word graph and refine.
Rejected after measuring: larger recognizer batches (32 lines / 6000 px: 17.4 -> 19.9 s on 16 pages, slower), a
formula-cue minimum before the formula detector (4 or 10 cues: OmniDocBench formula score 0.550 -> 0.572 for little
time), skipping the handwriting reader per line by lexicon (`HandwritingLexiconSkip` 0.9: 3%), a larger gen-0 budget
(no change).

Accuracy (`score.py` word F1; OmniDocBench sample and held-out scorers; handwriting: bag-of-words F1 against the notebook
annotations), Python's reading against the default and PicoOCR:

| | Reference | Default | PicoOCR |
| --- | --- | --- | --- |
| bench word F1: arxiv / prose / synth / all | 0.8906 / 0.9996 / 0.9419 / 0.9466 | 0.8918 / 1.0000 / 0.9419 / 0.9472 | 0.8675 / 0.9998 / 0.6554 / 0.8639 |
| OmniDocBench 51: allF1 all / en / zh | 0.9061 / 0.9672 / 0.8576 | 0.9058 / 0.9668 / 0.8576 | 0.8798 / 0.9461 / 0.8257 |
| OmniDocBench 51: body F1, TEDS, formula (lower is better) | 0.8683, 0.5446, 0.5500 | 0.8682, 0.5455, 0.5500 | 0.7146, 0.3923, 0.5378 |
| held-out 40: allF1 all / en / zh | 0.9016 / 0.9392 / 0.9124 | 0.9005 / 0.9382 / 0.9124 | 0.9001 / 0.9234 / 0.9124 |
| held-out 40: body F1, TEDS, formula | 0.8750, 0.4725, 0.4809 | 0.8744, 0.4723, 0.4809 | 0.8406, 0.4267, 0.5446 |
| handwritten notebooks (20) | 0.4467 | 0.4467 | 0.2760 |

The held-out Chinese allF1 is 0.912424 for NanoOCR in either mode against 0.912432 for PicoOCR. `Reference` is
byte-identical to the build before this work on all 114 pages of the three sets (and so to Python wherever that build
was; *Validation*).

## Command line

`dotnet tool install -g NanoOCR.Cli` puts `nano-ocr` on the PATH, with the models built in (`--models DIR` reads another
model folder instead).

```
nano-ocr download [--models DIR]                      # the released model folder from Hugging Face
nano-ocr INPUT [INPUT ...] [--models DIR] [--out DIR] [--json] [--html] [--md] [--overlay] [--pdf] [--format md|html|json]
         [--pages N] [--threads 4] [--dpi 300] [--no-math] [--keep-furniture] [--plain] [--merge-tables] [--title-levels]
         [--no-doc-title] [--classify] [--no-sideways] [--slanet] [--slanet-model F] [--tables] [--reference] [--tune NAME=VALUE]
         [--sequential]
nano-ocr classify FILES [--models DIR] [--no-model]   # each page's category and the page-type probabilities
nano-ocr bench FILES [--models DIR] [--threads N] [--runs R] [--no-math] [--classify] [--no-sideways] [--slanet]
         [--reference] [--tune NAME=VALUE] [--many]
```

The same outputs as `python -m myna_ocr.cli` (`<name>.json`, `<name>.html`, `<name>.p<k>.png` overlays and
`<name>.searchable.pdf`) plus `<name>.md`; without any of the output switches all five are written. Several inputs are
read through `ConvertMany` (`--threads` pages at once); `--sequential` reads one page at a time with every thread on it
(the same outputs). `--reference` is Python's reading (with `--no-sideways`, Python's output on every page); `--tune`
changes one `ReadingTuning` setting (`batch`, `batch-width`, `hw-conf`, `hw-lexskip`, `hw-page`, `hw-page-conf`,
`math-cues`, `lazy-r6`). `bench --many` times `ConvertMany` over the files.

## Validation

Every area is tested against the Python reference with fixtures generated by `tools/reference/*.py` (not committed; tests
skip without them). **PDFs are the exception to every "byte-identical" below since they are read with X-Ray.Pdf**: Python draws them
with PDFium, so the models see slightly other pixels. For `digital`, `scanned` and `arxiv_math` the HTML, the text and the structure are
held equal to Python's by the interpreter tests, boxes to 2 pixels and confidences to 0.0005; they have no replay. The figures below
that name all 15 documents were measured with PDFium. The acceptance test is `PipelineParityTests`: all 15 documents (20 pages) of `tests/data`,

- **replay** (the models serve onnxruntime's recorded outputs, every feed checked): every page's HTML and page JSON
  byte-identical to Python's, every model feed equal (GlyphTree's neighbour slots excepted where Python breaks distance
  ties with a CPU-dependent `np.argpartition`; see `MathTests`);
- **interpreter** (this library's own models): the same, except one line confidence that model float noise moves across
  the 4th-decimal rounding boundary (`multipage_g4`, 0.98405918 vs 0.98404692).

The CLI's `.json`, `.html` and `.searchable.pdf` are byte-identical to Python's CLI, and the overlays pixel-identical.

Beyond the committed corpus, `ExtraCorpusTests` runs the same comparison over any traced folder (documents that cannot be
committed; see its doc comment), and `ExtraCorpusIsolate` names the model whose interpreter noise moves a page. On 91
scanned and born-digital page images (an OmniDocBench sample of 51 and a held-out 40, 51 of them JPEGs), with
`SidewaysFallback` off: **replay** gives every page's HTML and JSON byte-identical to Python's and every feed equal,
except WordGraph's neighbour slots on 42 pages, where Python's NumPy fallback breaks distance ties with `np.argpartition`
and this port, like Python's own `native/wgnb.c`, takes the lower index (traced with the native library loaded, those
pages replay with every feed equal, and Python's output is the same either way). **The CLI's HTML** is byte-identical
on 90 of 91 pages (89 with the sideways fallback on, which rereads one page by design); the one left is a CTC frame of `rec_topk_C.onnx` where blank and a character are 4e-5 apart in
log-probability (Python reads the character twice). The page JSON of 17 other pages differs only by interpreter noise: a
coordinate on a rounding boundary (`det.onnx`, `formdet.onnx`), a detector logit 3e-6 from the 0.3 hysteresis threshold
(one line box a detector cell wider, two pages), and line confidences moved by 0.0005-0.002 where that noise changed a
crop.

What is not Python's is tested against its own reference:

- `MathSwitchTests`: `Math = false` against Python run with the formula models removed from the model folder
  (`tools/reference/trace_nomath.py`), replay and interpreter, all 15 documents: byte-identical (the interpreter with the
  same `multipage_g4` confidence note). Time saved (corpus, 4 threads, best of 3, two interleaved rounds): 7.4-7.9 s →
  6.2-6.6 s for the 20 pages; `arxiv_math` 737-829 → 477-513 ms, `page_math` 304-316 → 115 ms, `synth_formula`
  416-445 → 223-232 ms, and 10-30% on scans without formulas (the formula detector runs on every scanned page).
- `PageTypeTests`: the page-type input byte-identical to PicoOCR's `pagetype_input.letterbox` (OpenCV INTER_AREA) and the
  probabilities within 1.7e-5 of ONNX Runtime on all 20 corpus pages (`tools/reference/dump_pagetype.py`); against
  PicoOCR's own C# classifier on the same page images, inputs and probabilities are bit-identical. Classifying leaves the
  reading unchanged. `ClassifierRules` and `RoutingTable` pin the recalibrated checks and the routing table.
- `MarkdownTests`: PicoOCR's markdown tests, NanoOCR's label mapping and table conversion, and the HTML-vs-markdown text
  check on every corpus page.
- `SidewaysTests`: the corpus by replay with the fallback on, and `tests/sideways/synth_sideways.png`
  (`tools/corpus/make_sideways.py`): read upright, its table is noise (as in Python); with the fallback, the table with all
  its rows, its caption and its note, in reading order.

- `SlaNetTests`, `ControlFlowTests`: SLANet_plus against the prototype (`tools/reference/dump_slanet.py`, which runs
  `tools/slanet` with onnxruntime): the model input byte-identical, the interpreter's outputs within 1.5e-5 of
  onnxruntime and the decoded tokens identical on 17 OmniDocBench table crops (decoders of 8 to 501 steps; local data) and
  on every corpus table; decoding, units, matching, HTML, the empty-row drop and the gate identical on every corpus table;
  whole pages with the stage on byte-identical (replay) to the prototype run where the stage runs. The decoder is an ONNX
  `Loop`, checked on its own against onnxruntime (trip count, zero iterations, a carried value that changes rank, nested
  `If`). Over the 91 OmniDocBench pages (`SlaNetTests.ExtraCorpus`, replay): all 112 tables identical, 90 of 91 pages
  identical (the one left is a known non-table difference of NanoOCR's own reading). Where the C# stage is not the
  prototype's `render()`: it runs at the end of `_blocks`, in the frame the page is read in, so a turned or deskewed page
  matches cells against segments in the same frame (the prototype matched frame cells against page coordinates and lost
  the table of `multipage_g4` p1), and `page_html`'s own passes (Chinese and Japanese spacing, ligatures) apply to
  SLANet's tables as to NanoOCR's.

## Packaging

`.devops/azure-pipelines.yml` publishes on every push to `main`: CalVer `yy.M.<buildId % 65536>` stamped on every
package of a run, the `nuget-curiosity-org` service connection. One run packs `NanoOCR`, `NanoOCR.Models`, the
`NanoOCR.Cli` tool (a pointer package and one `NanoOCR.Cli.<rid>` package per runtime), and PicoOCR's `PicoOCR` and
`PicoOCR.Cli`; the per-runtime packages are pushed before the pointer packages.

The model weights are committed: `src/NanoOcr.Models/Models` is the released folder as published (revision `cb972d4a`;
every file's SHA-256 in `src/NanoOcr.Models/SHA256SUMS`, checked by `EmbeddedModelsTests`), so neither a clone nor the
pipeline downloads anything. The models package keeps the folder's `LICENSE`, `NOTICE` and `DATA.md` under `models/`. It
also embeds `src/NanoOcr.Models/SlaNet/slanet_plus.onnx` (7.8 MB; it is not in the released folder), PaddleOCR's
SLANet_plus converted to ONNX by a documented, deterministic step (`SlaNet/README.md`: SHA-256 `8e849331…a7e09`), with its
Apache-2.0 `LICENSE` and README under `models/slanet/`.

```
dotnet build NanoOcr.slnx -c Release
dotnet test --project tests/NanoOcr.Tests -c Release     # models from src/NanoOcr.Models/Models; NANO_FIXTURES for the fixtures
dotnet pack src/NanoOcr.Models -c Release -o artifacts
```

## PicoOCR

[`pico/`](https://github.com/curiosity-ai/nano-ocr/tree/main/pico) is PicoOCR, the C# port of
[Indra OCR](https://github.com/datalab-to/indra) that was published as NanoOCR until 26.12: a 1M-parameter CPU pipeline,
faster than NanoOCR and less accurate on tables, math and handwriting. Its packages are `PicoOCR` and `PicoOCR.Cli`
(command `pico-ocr`). Its code is Apache-2.0, but the Indra model weights it embeds are under Datalab's modified
OpenRAIL-M license, which restricts their use; its packages ask you to accept both. See
[`pico/README.md`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/README.md).

## License

NanoOCR's code and models are Apache-2.0: [`LICENSE`](https://github.com/curiosity-ai/nano-ocr/blob/main/LICENSE) and
[`NOTICE`](https://github.com/curiosity-ai/nano-ocr/blob/main/NOTICE) (Myna OCR and its released weights, SLANet_plus,
the page-type model, code carried over from PicoOCR). The model folder's own notices are in
[`src/NanoOcr.Models/Models`](https://github.com/curiosity-ai/nano-ocr/tree/main/src/NanoOcr.Models/Models). PicoOCR, in
`pico/`, has its own: [`pico/LICENSE`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/LICENSE) for the code and
[`pico/MODEL_LICENSE`](https://github.com/curiosity-ai/nano-ocr/blob/main/pico/MODEL_LICENSE) for its weights.
