# pagetype.onnx

NanoOCR's page-type model ([curiosity-ai/nano-ocr](https://github.com/curiosity-ai/nano-ocr),
`src/NanoOcr/Models/Assets/pagetype.onnx`, Apache-2.0), embedded in `MynaOcr.dll` as `MynaOcr.pagetype.onnx` for
`MynaOcrOptions.ClassifyPages` and `PageRouter`.

MobileNetV3-Small (timm's `mobilenetv3_small_100.lamb_in1k`, Apache-2.0) with a one-channel stem and a four-way head,
fine-tuned by NanoOCR on permissively licensed pages (DocLayNet, PubLayNet, FATURA2, NoTeS-Bank, GNHK, COCO-Text,
Total-Text, CORD and rendered pages) to tell `printed`, `table`, `handwritten` and `photo` pages apart. NanoOCR's
`tools/pagetype/README.md` lists every training source with its licence, the input (`pagetype_input.py`) and the
evaluation. Input: the upright gray page, long side scaled to 512 with OpenCV's INTER_AREA, top-left on a white
512x512 square, as gray / 255; output: four probabilities.

| File | SHA-256 |
| --- | --- |
| pagetype.onnx | a3a54bc8d96301065c6517e8b1881f42a7eed9856347ac12ba305f6c2b60cd8f |
