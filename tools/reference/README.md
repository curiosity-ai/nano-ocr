# Reference fixtures

Python scripts that run the **original** pipeline (`pip install indra-ocr==0.3.1`, from https://github.com/datalab-to/indra) and the libraries it is
built on, and dump what they compute, so the C# port can be checked against them. They need
`indra-ocr==0.3.1 numpy onnx onnxruntime opencv-python-headless pypdfium2 pillow reportlab pikepdf` and the
model folder (`huggingface-cli download datalab-to/indra-ocr --revision v3.1 --local-dir models`).

| Script | Writes | Checked by |
| --- | --- | --- |
| `make_test_documents.py [dir]` | the test corpus: rendered pages (two-column, rotated, skewed, Chinese, math), a digital and a scanned PDF, TIFFs in every compression, and input-handling files. Deterministic; committed under `tests/data/documents` | everything below |
| `dump_layers.py --models M` | `tests/data/reference/layers/<model>.npz/.json`: every node output of each model on real inputs, from ONNX Runtime | `LayerParityTests` |
| `dump_imaging.py` | `tests/data/reference/imaging/`: OpenCV's resize, warpAffine, connected components, gray decoding and TIFF pages | `ImagingParityTests` |
| `dump_pipeline.py --models M` | `tests/data/reference/pipeline/`: per document the orientation, skew, upright page, boxes, per-line recognition and final page; for PDFs the renders, text layers and pages in auto and OCR mode; the math page with `--math` | `PipelineParityTests` |

| `dump_sumo.py --models M --what layers\|imaging\|pipeline` | `tests/data/reference/sumo/`: every node of SumoOCR's `det.onnx`/`rec.onnx` from ONNX Runtime (and at `ORT_ENABLE_EXTENDED`), its OpenCV calls (`findContours`, `minAreaRect`, `fillPoly`, `warpPerspective`, cubic resize with and without IPP) and per page every stage of `sumoocr` 1.0.0. Needs `sumoocr` on `PYTHONPATH` and its model folder (`SumoModels.Load()` downloads it) | `SumoLayerParityTests`, `SumoImagingParityTests`, `SumoPipelineParityTests` |

`tests/data/reference/` is git-ignored (a few hundred MB). The parity tests skip, rather than
fail, when it is absent.
