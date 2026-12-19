"""The page-type model (PicoOCR's pagetype.onnx, embedded in NanoOcr) on every page of tests/data, through ONNX Runtime:
the reference for PageTypeModel (tests/fixtures/pagetype/<doc>.npz: per page `input` (the letterbox, uint8) and `probs`).

The input is PicoOCR's tools/pagetype/pagetype_input.py, reproduced here (the long side scaled to 512 with INTER_AREA,
top-left on a white square, gray / 255). The page images are the ones the Python pipeline reads: read_image /
_tiff_frames for images, load_page(pdf, i, DPI).gray for PDF pages.

  python tools/reference/dump_pagetype.py
"""
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
MYNA_SRC = os.environ.get("MYNA_OCR_SRC") or os.path.normpath(os.path.join(DOTNET, "..", "myna-ocr"))  # a checkout of the upstream Myna OCR repository
sys.path.insert(0, MYNA_SRC)
SIDE = 512


def letterbox(gray, side=SIDE):
    h, w = gray.shape
    s = side / max(h, w)
    sw, sh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    out = np.full((side, side), 255, np.uint8)
    out[: min(sh, side), : min(sw, side)] = small[:side, :side]
    return out


def pages(path):
    from myna_ocr import pipeline as P
    if P.is_pdf(path):
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(path)
        for i in range(len(pdf)):
            yield P.load_page(pdf, i, P.DPI).gray
        pdf.close()
    else:
        yield from (P._tiff_frames(path) or [P.read_image(path)])


def main():
    sess = ort.InferenceSession(os.path.join(DOTNET, "src", "NanoOcr", "Routing", "Assets", "pagetype.onnx"))
    out = os.path.join(DOTNET, "tests", "fixtures", "pagetype")
    os.makedirs(out, exist_ok=True)
    data = os.path.join(DOTNET, "tests", "data")
    for f in sorted(os.listdir(data)):
        ins, probs = [], []
        for gray in pages(os.path.join(data, f)):
            lb = letterbox(gray)
            p = sess.run(None, {"x": (lb.astype(np.float32) / 255.0)[None, None]})[0][0]
            ins.append(lb)
            probs.append(p.astype(np.float32))
        np.savez_compressed(os.path.join(out, os.path.splitext(f)[0] + ".npz"), input=np.stack(ins), probs=np.stack(probs))
        print(f, [" ".join(f"{v:.3f}" for v in p) for p in probs])


if __name__ == "__main__":
    main()
