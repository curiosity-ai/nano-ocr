# NanoOCR.Models

`Models/` is the released Myna OCR model folder, [greasebird/myna-ocr](https://huggingface.co/greasebird/myna-ocr) on
Hugging Face at revision `cb972d4a26b23913321752586b580e673c678feb` (Apache-2.0, code and weights: `Models/LICENSE`,
`Models/NOTICE`, `Models/DATA.md`), committed as released: every file but the repository's `.gitattributes`. Each
file's SHA-256 is in `SHA256SUMS` (checked against the hashes Hugging Face records for that revision when the folder
was committed) and `EmbeddedModelsTests` checks the folder against it and the built assembly against the folder.

`SlaNet/` is PaddleOCR's SLANet_plus converted to ONNX (Apache-2.0, `SlaNet/README.md`), which is not part of the
released folder.

Both are embedded in `NanoOcr.Models.dll` as `NanoOcr.Models/<file>`, which NanoOCR's `ModelLocator` extracts once to
a cache folder. The largest file is 7.4 MB, so the folder is plain git (no LFS).

To update the models: replace `Models/` with the new release, regenerate `SHA256SUMS`
(`cd Models && sha256sum * > ../SHA256SUMS`), update the revision above, and run the tests.
