# NanoOCR — Pure C# Port of Myna OCR (and PicoOCR in `pico/`)

This repository holds two pure C# OCR engines, both published to NuGet from one pipeline:

| | What | Packages | Licence |
| --- | --- | --- | --- |
| **NanoOCR** (the root) | C# port of [Myna OCR](https://github.com/BevinV/myna-ocr) (`myna_ocr` 1.0.0, Python) | `NanoOCR`, `NanoOCR.Models`, `NanoOCR.Cli` (command `nano-ocr`) | Apache-2.0, code and weights (`LICENSE`, `NOTICE`) |
| **PicoOCR** (`pico/`) | C# port of [Indra OCR](https://github.com/datalab-to/indra) (`indra-ocr` 0.3.1) | `PicoOCR`, `PicoOCR.Cli` (command `pico-ocr`) | code Apache-2.0 (`pico/LICENSE`), weights Datalab's modified OpenRAIL-M (`pico/MODEL_LICENSE`) |

**History, so the names make sense.** Until 26.12 this repository was the Indra port, published as NanoOCR. The Myna
port was developed in `theolivenbaum/myna-ocr` (`dotnet/`, imported here with its history up to `31ec8a7`) and
published as MynaOCR. Myna OCR's weights are Apache-2.0 where Indra's restrict use, so the Myna port took the NanoOCR
name and the Indra port became PicoOCR. Where code says "PicoOCR" about the origin of a file (`Ported from PicoOCR
(pico/ in this repository)`), it means the Indra port.

**Naming.** Prose about our engine says NanoOCR (or PicoOCR); credit and provenance keep the upstream names: Myna OCR,
its model folder (`greasebird/myna-ocr`), the `myna_ocr` Python package the reference scripts import, the `MYNA_*`
switches of the Python pipeline (`PORTING.md`), and strings the outputs carry (`MynaInvisible` in the searchable PDF,
`myna_*` keys in `*.tables.json`), which stay byte-identical to Python's. Package ids `NanoOCR*`; assemblies,
namespaces, projects and folders `NanoOcr*`; the public entry types `NanoOCR` and `NanoOcrOptions`.

`pico/CLAUDE.md` is PicoOCR's own guide and wins inside `pico/`. The rest of this file is about NanoOCR.

## NanoOCR

The Python sources of Myna OCR are the **normative specification: when C# and Python disagree, Python is right.**
Read the Python for a stage before writing its C#, and name the Python function in the doc comment. `PORTING.md` has
the porting conventions (scope, naming, types, numerical fidelity); read it before touching a stage. The port owns its
tensor math, ONNX interpreter, image operations and PDF text layer: **no ONNX Runtime, no OpenCV**, no other inference
or vision library. SkiaSharp decodes images; X-Ray.Pdf (managed, curiosity-ai/x-ray-others) reads and draws PDFs, with
PDFium's text page ported on top (`Pdf/TextPage.cs`; PORTING.md, *PDFs*). Its version is `XRayPdfVersion` in `XRayPdf.props`.

### Layout

```
NanoOcr.slnx, Directory.Build.props, XRayPdf.props, global.json (Microsoft.Testing.Platform runner)
src/NanoOcr/            the library (NuGet NanoOCR; net11.0)
  Onnx/ Core/           ONNX interpreter (ProtoReader, InferenceSession, operators, fusion), GEMM, parallelism
  Imaging/              OpenCV-exact image operations, decoders (PNG, JPEG, TIFF/CCITT)
  Detection/ Recognition/ Text/ Layout/ Math/ Marks/ Tables/   the Myna stages, one C# file per Python module
  Output/               render (HTML), export (JSON, overlays, searchable PDF), Markdown/ (PaddleOCR-style, from PicoOCR)
  Pipeline/             Converter (pipeline.py), NanoOCR (the public API), ConvertMany's page pool
  Routing/              PageType (page-type model, Assets/pagetype.onnx), PageClassifier, PageRouting, TableEscalation, PageRouter
  ModelLocator.cs       the model folder: NanoOcrOptions.ModelDir, else the NanoOCR.Models package (extracted once)
src/NanoOcr.Models/     NuGet NanoOCR.Models: Models/ (the released folder, committed), SlaNet/ (SLANet_plus), SHA256SUMS
src/NanoOcr.Cli/        nano-ocr (NuGet NanoOCR.Cli, a RID-specific .NET tool; net11.0)
tests/NanoOcr.Tests/    xUnit v3 on Microsoft.Testing.Platform
tests/data/             the documents the tests read (committed); tests/fixtures/ is generated (git-ignored, ~1.3 GB)
tools/reference/        Python scripts that dump the reference fixtures from the upstream pipeline
tools/corpus/ routing/ slanet/ tables/   corpus generators and the research behind routing, SLANet and table escalation
pico/                   PicoOCR (its own solution, props, README, CLAUDE.md, licences)
.devops/                the one Azure DevOps pipeline (both engines)
```

### The models are committed

`src/NanoOcr.Models/Models` is the released Myna OCR model folder (Hugging Face `greasebird/myna-ocr`, revision
`cb972d4a`, 50 files, 69 MB, largest 7.4 MB, plain git, no LFS), every file's SHA-256 in `SHA256SUMS`. The package
embeds it as `NanoOcr.Models/<file>`; `ModelLocator` extracts it once to `%LOCALAPPDATA%/NanoOCR/models/<hash>`. The
tests (`TestData.Models`) and the CLI default to it, so a clone needs no download. `EmbeddedModelsTests` checks the
folder against `SHA256SUMS` and the built assembly against the folder; the test project builds `NanoOcr.Models` without
referencing it (it is copied to `embedded-models/`), so `ModelLocatorTests` still sees no models package. To update the
models, follow `src/NanoOcr.Models/README.md`. Never put research data there.

### Engineering conventions

- **.NET 11, C# preview**, everywhere: X-Ray.Pdf has no older target. Zero build warnings.
- **Reproduce numpy's float32 semantics** where they decide an output (`Core/Py.cs`, `Core/FastNp.cs`): pairwise
  float32 sums, `np.median`, banker's rounding, NEP 50 narrowing in arithmetic and comparisons, stable sorts. Unicode
  through `Core.PyUnicode` / `PyNormalize`, regex classes through `Core.PyRe`.
- **Bit-exact OpenCV** for every image operation (resize, warp, remap, morphology, thresholds, connected components);
  each is pinned to the byte by `ImagingParityTests` / `RemapTests` / `ConnectedComponentsTests`.
- **Model inference matches onnxruntime within float tolerance** (summation order differs); the pipeline's decisions
  are far from their boundaries, so outputs are identical on the corpus. Fusion must not change arithmetic
  (`FusionTests.FusedGraphEqualsUnfused`); wider kernels keep each output's FMA chain.
- **Configuration is code, not environment.** Everything lives on `NanoOcrOptions`, `ReadingTuning`, `Parallelism`;
  the library reads no environment variables. Only the test harness does (`NANO_MODELS`, `NANO_FIXTURES`,
  `NANO_DOCUMENTS`, `NANO_BENCH*`, `NANO_DEBUG_*`, `NANO_EXTRA_*`, ...).
- **Pooled buffers are not zeroed**: a kernel that reads before writing clears first.
- **What is not Python's is opt-in or measured.** `ReadingTuning` departures, `Math`, `SidewaysFallback`, `SlaNet`,
  `TableQuality`, `ClassifyPages`, the PaddleOCR-style markdown: each has its own reference and tests (README,
  *Validation*). A change that moves an output must say why.
- Never commit OmniDocBench, IAM, RVL-CDIP or other research-only data, outputs or derived rows; the research tools
  read them from local folders. `tests/data/arxiv_math.pdf` (a third-party paper extract) stays git-ignored.

### Validation

```bash
dotnet build NanoOcr.slnx -c Release
dotnet test --project tests/NanoOcr.Tests -c Release      # or: dotnet run -c Release --project tests/NanoOcr.Tests
```

Without fixtures the parity tests skip. With `tests/fixtures` generated (`tools/reference/*.py`, run with a Python
that has `myna_ocr` 1.0.0 installed or a checkout of the upstream repository at `MYNA_OCR_SRC`, default `../myna-ocr`)
the suite is 698 tests, 650 passing and 48 skipping on purpose (benchmarks, diagnostics, extra corpora). The CLI's
`.json`, `.html` and `.searchable.pdf` are byte-identical to Python's CLI for images; a PDF is drawn by another renderer than
Python's, so its text and structure are equal and its boxes and confidences within stated tolerances (README, *Validation*). Performance work follows the
[`measuring-performance`](https://github.com/curiosity-ai/PaddleOCR/tree/main/.claude/skills/measuring-performance)
skill of the sibling port; the figures are in the README's *Speed* section.

## Publishing

`.devops/azure-pipelines.yml`, on every push to `main` (no path filter; `pr: none`, since every run publishes): CalVer `yy.M.<buildId % 65536>` stamped on every
package via `/p:Version`, `windows-latest`, the .NET 11 SDK, the `nuget-curiosity-org` service connection. It packs
`NanoOCR`, `NanoOCR.Models`, `NanoOCR.Cli` and `PicoOCR`, `PicoOCR.Cli`; both tools are RID-specific (`dotnet pack`
writes a pointer package and one `<id>.<rid>` package per runtime), and the pipeline pushes everything else first and the
two pointer packages last. Checked-in `<Version>` values are placeholders for local builds. NuGet READMEs: the root
README for NanoOCR's packages, `pico/README.md` for PicoOCR's; both use absolute GitHub URLs (nuget.org resolves no
relative links). PicoOCR's packages use `PackageLicenseFile` (its `LICENSE` plus `MODEL_LICENSE`) with licence
acceptance; never declare them plain Apache-2.0.

Consumers (X-Ray.Content's optional OCR pass among them) reference `NanoOCR` and `NanoOCR.Models`; a rename of a public
type or enum member is a breaking change for them.
