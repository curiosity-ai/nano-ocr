# Porting conventions (NanoOcr)

The C# port of `myna_ocr/` (Python package 1.0.0). **The Python code is the normative specification: when C# and
Python disagree, Python is right.** Read the Python for a stage before writing its C#, and name the Python function in
the C# doc comment (`/// Port of <c>detect.py: Detector.__call__</c>`).

## Scope

- Port only what runs with **default options and the released model folder** (`greasebird/myna-ocr` on Hugging Face,
  21 models). Every `os.environ.get("MYNA_...", default)` becomes a constant holding the default; a branch that only
  a non-default value reaches is not ported (say so in a comment where it matters). Examples of code that never runs
  with the release folder: `mathscan.py` (needs `mathdet.onnx`), `onnxlora.build` (no `*.lora.npz`), the
  `_Split` / `_Exit` / `_Sel2` recognizers in `ortsess.py`, `recmodel.py` and everything under `train/`.
- Not ported at all: openvino paths, torch paths, timing/logging/debug dumps, the `MYNA_NO_NATIVE` switch.
- `myna_ocr/native/*.c` are speed-ups with byte-identical Python fallbacks: port the **Python** behaviour; read the C
  for a faster formulation if you like.

## Layout and naming

- One namespace for the pipeline: `NanoOcr`. Infrastructure keeps its own: `NanoOcr.Onnx`, `NanoOcr.Core`,
  `NanoOcr.Imaging`, `NanoOcr.Pdf`.
- **Python module `foo_bar.py` -> C# `static partial class FooBar`** in `src/NanoOcr/<Area>/FooBar.cs`, holding the
  module's functions and constants. A Python class keeps its name (`Detector`, `Recognizer`). When a module contains a
  class with the module's name (`lexicon.py: Lexicon`), the module-level functions become static members of that class.
  Python `shrike/scan.py` -> `ShrikeScan`.
- Function `do_thing` -> `DoThing`; private `_do_thing` -> `private`/`internal` `DoThing`. Keep the Python name
  recognisable so the mapping stays auditable.
- Classes are `partial` where another area already contributed a `*.Shared.cs` part (`TextLines`, `PdfPage`, `Render`,
  `Lexicon`): add to them in your own file, do not edit the shared part except to fix a bug in it.
- Areas (folders): `Onnx/`, `Imaging/`, `Detection/` (detect, crop, refine, rules, pyramid), `Recognition/`
  (recognize, route, lexicon, labels, charlm, hangul, scriptfix), `Text/` (pdfpage, textlines, shrike/extract, PDF
  bindings in `Pdf/`), `Layout/` (wordgraph, structure, layout, tabnet, tables, ordernet), `Math/` (mathread, mathv1,
  glyphtree, mathtree), `Output/` (render, export), `Marks/` (shrike), `Pipeline/` (pipeline, cli).

## Types

- Page types are in `Document/Document.cs` (`Seg`, `Block`, `Page`, `Word`, `Box`). **Boxes are `float[4]`** and alias
  like numpy arrays: mutate in place where Python mutates in place, `Box.Copy` where Python copies.
- Images: `Imaging.GrayImage` (uint8, row-major) for `np.uint8` 2-D arrays. Use `float[]` / `double[]` with explicit
  width/height for other dtypes, or a small struct of your own inside your area.
- Models: every model goes through `Onnx.IModelSession`, obtained from a `Onnx.ModelProvider` (`provider.Open(path)` is
  `ortsess.session(path, threads)`; `provider.ModelExists(path)` is `onnxlora.exists`). Components take a
  `ModelProvider` in their constructor in place of Python's `threads`. Never construct `InferenceSession` directly
  outside `Onnx/`. Tensors: `Onnx.Tensor` (`Float`, `Int64`, `Bool`; every ONNX integer type is held as int64).
- Python `str` indexes by code point. Use `System.Text.Rune` / `Core.Py.CodePoints` where indexing or `len()` matters
  on non-BMP text.

## Numerical fidelity (the part that decides whether outputs match)

- **Reproduce numpy's dtypes.** float32 arrays stay `float`, float64 stays `double`, Python floats are `double`.
  NEP 50: a Python float meeting a float32 array is narrowed to float32, in arithmetic **and in comparisons**.
  `np.median` / `np.mean` / `np.sum` of float32 are `Core.FastNp.Median`, `Core.Py.Mean` / `Core.Py.PairwiseSum`
  (numpy's pairwise summation); integer `np.median` gives float64.
- Python `round()` is banker's rounding (`Core.Py.Round`); `int()` truncates toward zero; `//` and `%` floor
  (use `Math.Floor`-based helpers, not C#'s truncating `/` and `%`, whenever an operand can be negative).
- Sorting: Python's `sorted` / `list.sort` are **stable**; C#'s `Array.Sort` / `List.Sort` are not. Use LINQ
  `OrderBy` (stable) or sort `(key, index)` pairs. `np.argsort` default (quicksort) is not stable either, but numpy's
  introsort on small arrays is deterministic: where ties can occur and order matters, check what numpy returns and
  match it (`kind="stable"` in Python means stable).
- **Unicode:** use `Core.PyUnicode` (CPython 15.1 tables) for `isalpha`/`isdigit`/`isupper`/`category`/
  `bidirectional`/`combining`, and `Core.PyNormalize` for `unicodedata.normalize`. Do not use `char.IsLetter`,
  `string.Normalize` (a no-op under invariant globalization) or `CharUnicodeInfo`. Python's `str.lower()` ~
  `ToLowerInvariant()`; `str.strip()` / `split()` -> `PyUnicode.Strip` / `PyUnicode.Split`.
- **Regex:** .NET `\w` is not Python's `\w` (`Core.PyRe.W`, `NotW`, `Letter` give Python's classes). `\d` agrees.
  Python `re.match` anchors at the start only (`\G` or `^` with care), `re.fullmatch` at both ends. Use
  `RegexOptions.CultureInvariant`.
- **OpenCV must be bit-exact** (`cv2.resize`, `warpAffine`, morphology, thresholds, connected components): the
  existing `Imaging/` ports (from PicoOCR) are byte-exact against OpenCV 4.x for the paths they cover; extend them in
  the same spirit and pin new ones with byte-level tests. The Python reference uses `opencv-python-headless` 4.14.
- Model outputs from our interpreter match onnxruntime within float tolerance, not bit-exactly; decisions far from
  their thresholds make the pipeline's output identical anyway. Never "fix" a parity gap by changing a threshold.

## PDFs

Python reads PDFs with PDFium (pypdfium2 4.30, build 6462). `src/NanoOcr/Pdf/` answers the same questions with X-Ray.Pdf, which is
managed and lets several threads read one document:

| Python asks PDFium for | Here |
| --- | --- |
| page size, rotation, rendering (`FPDF_RenderPageBitmap`) | `PdfPage`: the crop box and `/Rotate`, PDFium's display matrix; X-Ray.Pdf's `SoftwareRasterizer` with annotations and without form fields, enlarged images blended (`InterpolateImages`; steps cost a scan accuracy), reduced to gray with PDFium's weights |
| page objects (`FPDFPage_GetObject`, `FPDFPath_*`, `FPDFFormObj_*`) | `PageContent`: a content processor that lists what is painted as PDFium does, one text object per operator |
| the text page (`FPDFText_*`) | `TextPage`: a port of `CPDF_TextPage` (cpdf_textpage.cpp, BSD-3-Clause), in float32, over those objects |
| glyph boxes, font names, flags, weights | `FontFacts` |
| web links (`FPDFLink_LoadWebLinks`) | `WebLinks`: a port of `CPDF_LinkExtract` |

Keep the port close to PDFium's code: what the pipeline does with generated spaces, line ends and boxes was tuned on it. Departures are
written where they are made: hidden optional content is not in the text, forms' boxes are in page space, vertical writing is read, a
file's `U+FFFE`/`U+FFFF` count as unmapped, control characters do not shift a web link's boxes. Limits on what a hostile file may ask for:
`PageContent.MaxItems`, `PdfSource.Limits`. PicoOCR compiles these files (all but `PdfDocument.cs`) into its own assembly.

## Validation (required for every ported stage)

Python reference environment: a Python with `myna_ocr` 1.0.0 installed (here `/home/user/pyref/bin/python`, editable
from a checkout of the upstream repository, which the scripts also find at `MYNA_OCR_SRC`, default `../myna-ocr`;
opencv 4.14, pypdfium2 4.30, onnxruntime 1.32). pypdfium2 is the reference's PDF reader only: this library reads PDFs with
X-Ray.Pdf (*PDFs* below). Models: the committed folder, `src/NanoOcr.Models/Models`
(`NANO_MODELS` overrides).

1. **Fixtures** are generated by Python scripts in `tools/reference/` into `tests/fixtures/<area>/` (git-ignored, never
   committed; tests skip when absent). Write a dump script per area (`tools/reference/dump_<area>.py`) that runs the
   real Python code on the corpus in `tests/data/` and records the inputs and outputs of the functions you port
   (monkeypatch-wrap them; JSON for structures, `.npz` for arrays; `tests/NanoOcr.Tests/Npz.cs` reads `.npz`).
2. **Model traces**: `tools/reference/trace_models.py` has recorded every onnxruntime run on the corpus into
   `tests/fixtures/trace/<doc>/` (inputs, outputs, and `pages.json` with the final HTML/JSON). Test a stage that calls
   models with `ReplayModels` (tests): it serves the recorded outputs and checks every feed your code builds against
   what Python fed onnxruntime. A stage whose feeds and results match through replay is validated independently of the
   interpreter.
3. Tests: xUnit v3 in `tests/NanoOcr.Tests/<Area>Tests.cs`, finding data through `TestData` (never a machine path).
   Run: `dotnet test --project tests/NanoOcr.Tests -c Release` or, for a filter,
   `dotnet run --project tests/NanoOcr.Tests -c Release -- --filter-class "*DetectionTests"`.
   The tests read the committed model folder; `NANO_MODELS` points them at another.
4. A stage is done when its tests compare against Python on **every** corpus document that reaches it and pass, with
   exact equality for integers, strings, labels and structure, and a stated tolerance for floats. PDFs are drawn by another renderer
   than Python's: `PipelineParityTests` and `TextLayerTests` hold text, structure and order exactly and state how far a box, a
   confidence and the pixels may be off. Report what was
   compared, what tolerance, and every remaining difference with its cause.

## Code style

.NET 11, C# preview, nullable on, zero warnings. Modern C#: spans, `stackalloc` for small scratch, `ArrayPool<T>.Shared`
for large buffers (pooled buffers are not zeroed), collection expressions, records, pattern matching,
`System.Numerics.Tensors.TensorPrimitives` / `Vector<T>` / `Vector256/512` where a loop is hot. Native-AOT compatible:
no reflection, JSON through a source-generated `JsonSerializerContext`. The library reads no environment variables.

## Reference mode and the speed settings

`NanoOcrOptions.Reference = true` (and the `Converter(models, threads)` constructor, which every parity test uses) reads
exactly as Python reads. Without it the reading takes `NanoOcrOptions.Tuning` (`ReadingTuning.Default`), the measured
departures from Python made for speed: each is a named setting of `ReadingTuning` whose Python value is the default of
`ReadingTuning.Python`, and each was measured for speed and for accuracy against PicoOCR and against Python (README,
*Speed*). A new departure goes there too, off in `ReadingTuning.Python`. Work that leaves every output byte-identical
(concurrency, faster kernels and image operations) needs no setting; replayed model runs (`ReplayModels`) must then be
taken on one thread, since concurrent batches reach the models in another order.

## Extensions that are not Python's

Everything the Python package does not do lives behind `NanoOcrOptions` (`Math`, `ClassifyPages`, `KeepImages`,
`SidewaysFallback`, `Markdown`, `KeepFurniture`, `SlaNet`, `TableQuality`) and is validated against its own reference (README, *Validation*). An
extension may be on by default only when it leaves every corpus page byte-identical to Python and changes no model run
(`SidewaysTests.CorpusUnchanged` proves that by replay for the sideways fallback); the HTML and JSON stay Python's, and
the markdown is rendered from the same block texts as the HTML. Code ported from PicoOCR (`Output/Markdown/`, `Routing/`)
names its origin in a comment. `Tables/` (`SlaNet`) is the port of the prototype in `tools/slanet` and is validated against it
(`tools/reference/dump_slanet.py`).
