# MynaOCR (.NET)

A pure C# (.NET 11) port of the Myna OCR pipeline (`myna_ocr/`, Python package 1.0.0): PDFs (text layer, OCR of scans and
image areas, hybrid pages) and images (PNG, JPEG, TIFF incl. multi-page, ...) to reading-order HTML and JSON with boxes,
with layout, tables, math (text layer and scans), 26 scripts and strike / underline marks. It runs the released model
folder ([`greasebird/myna-ocr`](https://huggingface.co/greasebird/myna-ocr), 21 models) with its own ONNX interpreter:
no ONNX Runtime, no OpenCV. SkiaSharp decodes images; PDFium (native) reads PDFs. Porting rules: [PORTING.md](https://github.com/theolivenbaum/myna-ocr/blob/main/dotnet/PORTING.md).

Beyond the Python pipeline it writes PaddleOCR-style markdown (the format NanoOCR and the PaddleOCR-VL port write), can
skip formula reading, classifies pages with NanoOCR's page-type model for routing, and reads tables printed a quarter turn
on scanned pages. Packages:

| Package | What it is |
| --- | --- |
| `MynaOCR` | the library (native: SkiaSharp, PDFium) |
| `MynaOCR.Models` | the released model folder embedded (53 MB); reference it and no model folder or download is needed |

## Use

```csharp
using MynaOcr;

// models: the MynaOCR.Models package when referenced, or ModelDir = a folder from `myna-ocr download`
var ocr = new MynaOCR(new MynaOcrOptions { Threads = 4 });
foreach (OcrPage p in ocr.Convert("paper.pdf"))
{
    File.WriteAllText($"p{p.Index}.md", p.Markdown);   // PaddleOCR-style markdown
    File.WriteAllText($"p{p.Index}.html", p.Html);     // reading-order HTML (Python's)
    File.WriteAllText($"p{p.Index}.json", p.Json);     // export.page_json: blocks, lines, words, boxes in px / 0..1 / pt
}
```

`OcrPage.Page` holds the segments and the blocks (label, box, reading order, table HTML). `MynaOCR.Converter` is the port
of `pipeline.Converter` (`Convert`, `PageFromPdf`, `PageFromImage`, `OcrSegments`, `Orient`, the model components). Every
Python option is fixed at its default; the library reads no environment variables. `MynaOcrOptions` (configuration in
code) holds what is not Python's:

| Option | Default | |
| --- | --- | --- |
| `ModelDir` / `ModelCacheDir` | null | the model folder; null: the embedded models, extracted once to `%LOCALAPPDATA%/MynaOCR/models/<hash>` (or `ModelCacheDir`); neither: an error that says how to get them |
| `Threads` | all cores | kernel threads per page |
| `Math` | true | false: no formula reading (MathV1 on scans, GlyphTree on the text layer); the page is read exactly as Python reads it with `formdet` / `mathenc` / `mathdec` / `glyphtree_mt` absent |
| `Markdown` | PaddleOCR style | `Pretty`, `DocTitle` (on), `TitleLevels`, `MergeTables` (off): PaddleOCR's `MarkdownConverter`, `AssignTitleLevels`, `MergeTablesAcrossPages` |
| `KeepFurniture` | false | keep headers, footers and page numbers in the markdown |
| `ClassifyPages` / `KeepImages` | false | NanoOCR's page-type model on each upright page (`Page.Type`), the page image on `Page.Image`, for `PageRouter` |
| `SidewaysFallback` | true | read a large unread inked region of a scanned page a quarter turn (below) |
| `SlaNet` / `SlaNetModel` | false / null | table structure from PaddleOCR's SLANet_plus, cells filled with Myna's text (below); the model from `slanet_plus.onnx` in the model folder, else the `MynaOCR.Models` package, unless `SlaNetModel` names a file |

**Markdown.** `Output/Markdown` is NanoOCR's port of PaddleX's markdown (itself following PaddleOcrSharp). Myna's labels
map onto PaddleOCR's: `heading` → `paragraph_title` (numbering decides the depth; the opening heading clearly larger than
the others → `doc_title`), `caption` → `table_title` (centred), `table` → one-line HTML table (every cell a `<td>`,
spans kept, PaddleOCR's styles), `equation` → display formula (`$$…$$`), `page_furniture` → header / footer (dropped
unless kept), everything else → text. Each block's text is the text the HTML shows (same joins, hyphenation, clean-up), so
the two say the same words in the same order; `MarkdownTests` checks that on every corpus page.

**Routing.** With `ClassifyPages`, `PageClassifier` sorts pages into printed / table / handwritten / photo / mixed from the
model's verdict checked against the reading, and `PageRouter<TOutput>` hands each page to the engine registered for its
category (Myna for print, PaddleOCR-VL for tables and handwriting, say):

```csharp
var myna = new MynaOCR(new MynaOcrOptions { ClassifyPages = true, KeepImages = true });
var router = new PageRouter<string>(myna)
    .When(PageCategory.PrintedText, page => page.Ocr.Markdown)
    .When(PageCategory.TableOrComplex, page => paddle.Parse(page.Image!))
    .Otherwise(page => page.Ocr.Markdown);
```

**Sideways fallback.** Myna turns a scanned page as a whole. A page with an upright running head and a table printed a
quarter turn is read upright, and the table comes out as noise. When the upright reading leaves a large inked region no
line covers (4% of the page's cells, a box of 15% of the page), the region is probed a quarter turn each way with
`orient`'s recognizer-confidence test; if one direction reads at 0.8 and 0.15 better than upright, the region is read and
laid out in that frame, its blocks mapped back and placed where the region sits, and the upright noise it covered dropped.
It changes none of the 20 corpus pages (replay proves it does not even probe one); on the 51-page OmniDocBench sample it
changes one page, the sideways table, which it reads (TEDS of the sample 0.557 → 0.577, English recall 0.944 → 0.982).

**Table structure (SLANet_plus).** With `SlaNet`, each table Myna finds is also read by PaddleOCR's SLANet_plus
(Apache-2.0, converted to ONNX; `src/MynaOcr.Models/SlaNet/README.md`), which gives rows, columns, spans and a box per
cell; Myna still decides what is a table and reads every word (`Tables/SlaNetTables.cs`, the port of the prototype in
`tools/slanet`). The block is cropped with half a line height of margin; its segments are cut into pieces at wide gaps;
lines of pieces are aligned to SLANet's rows by dynamic programming (its boxes drift vertically, its row order does not)
and each piece goes to the covering cell it overlaps most; rows left empty are dropped. A gate keeps Myna's own table when
SLANet's leaves more than 10 points more cells empty, or has fewer columns than a Myna table under 15% empty. Off by
default; off, nothing is loaded and every page is byte-identical to before. Measured with the OmniDocBench scorer (TEDS:
each annotated table against its best-matching predicted table; the data stays local):

| | sample, 51 pages: TEDS (17 tables) | TEDS-S | held-out, 40 pages: TEDS (65 tables) | TEDS-S |
| --- | --- | --- | --- | --- |
| NanoOCR | 0.392 | 0.466 | 0.428 | 0.512 |
| MynaOCR | 0.545 | 0.688 | 0.473 | 0.585 |
| MynaOCR, `SlaNet` | **0.585** | **0.718** | **0.486** | **0.602** |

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

## Command line

```
myna-ocr download [--models DIR]                      # the released model folder from Hugging Face
myna-ocr INPUT [INPUT ...] [--models DIR] [--out DIR] [--json] [--html] [--md] [--overlay] [--pdf] [--format md|html|json]
         [--pages N] [--threads 4] [--dpi 300] [--no-math] [--keep-furniture] [--plain] [--merge-tables] [--title-levels]
         [--no-doc-title] [--classify] [--no-sideways] [--slanet] [--slanet-model F]
myna-ocr classify FILES [--models DIR] [--no-model]   # each page's category and the page-type probabilities
myna-ocr bench FILES [--models DIR] [--threads N] [--runs R] [--no-math] [--classify] [--no-sideways] [--slanet]
```

The same outputs as `python -m myna_ocr.cli` (`<name>.json`, `<name>.html`, `<name>.p<k>.png` overlays and
`<name>.searchable.pdf`) plus `<name>.md`; without any of the output switches all five are written.

## Validation

Every area is tested against the Python reference with fixtures generated by `tools/reference/*.py` (not committed; tests
skip without them). The acceptance test is `PipelineParityTests`: all 15 documents (20 pages) of `tests/data`,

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
- `PageTypeTests`: the page-type input byte-identical to NanoOCR's `pagetype_input.letterbox` (OpenCV INTER_AREA) and the
  probabilities within 1.7e-5 of ONNX Runtime on all 20 corpus pages (`tools/reference/dump_pagetype.py`); against
  NanoOCR's own C# classifier on the same page images, inputs and probabilities are bit-identical. Classifying leaves the
  reading unchanged.
- `MarkdownTests`: NanoOCR's markdown tests, Myna's label mapping and table conversion, and the HTML-vs-markdown text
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
  identical (the one left is a known non-table difference of Myna's own reading). Where the C# stage is not the
  prototype's `render()`: it runs at the end of `_blocks`, in the frame the page is read in, so a turned or deskewed page
  matches cells against segments in the same frame (the prototype matched frame cells against page coordinates and lost
  the table of `multipage_g4` p1), and `page_html`'s own passes (Chinese and Japanese spacing, ligatures) apply to
  SLANet's tables as to Myna's.

## Packaging

`.devops/azure-pipelines.yml` (repository root) publishes on `main`: CalVer `yy.M.<buildId % 65536>`, the
`nuget-curiosity-org` service connection. The weights are not in git: the pipeline runs `myna-ocr download --models
dotnet/models` and packs `MynaOCR.Models` from that folder (`-p:MynaModelsDir=DIR`; packing fails without it, building
does not). Locally: `myna-ocr download --models dotnet/models`, then `dotnet pack src/MynaOcr.Models -c Release`. The
models package keeps the model folder's `LICENSE`, `NOTICE` and `DATA.md` under `models/`. It also embeds
`src/MynaOcr.Models/SlaNet/slanet_plus.onnx` (7.8 MB, committed: it is not in the released folder), PaddleOCR's
SLANet_plus converted to ONNX by a documented, deterministic step (`SlaNet/README.md`: SHA-256 `8e849331…a7e09`), with its
Apache-2.0 `LICENSE` and README under `models/slanet/`.

```
dotnet build MynaOcr.slnx -c Release
MYNA_MODELS=... MYNA_FIXTURES=tests/fixtures dotnet run --project tests/MynaOcr.Tests -c Release
```
