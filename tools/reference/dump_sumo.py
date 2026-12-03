"""Reference dumps for the SumoOCR tiny port (`pip install sumoocr==1.0.0`, models from
https://huggingface.co/docsumo/sumoOCR-tiny at revision 09471fb1612668491f9904a14e0407e76d7aaae8).

    python tools/reference/dump_sumo.py --models /path/to/sumoocr/models [--what layers,imaging,pipeline]

layers   tests/data/reference/sumo/layers/<det|rec>.npz/.json: every tensor ONNX Runtime computes for
         the graph after its QDQ fusions (QLinearConv, QLinearAdd, ...), under the original graph's
         tensor names, on real inputs (a detector input made by sumoocr's preprocess, line crops made
         by crop_line). Bytes are stored as uint8, so the C# test can demand equality.
imaging  tests/data/reference/sumo/imaging/: OpenCV's findContours, minAreaRect/boxPoints,
         fillPoly, warpPerspective, getPerspectiveTransform and resize on the shapes the pipeline uses.
pipeline tests/data/reference/sumo/pipeline/<doc>.json: per document the detector input size, the
         quads, the crops' sizes, every line's recognition, and the final lines.

The layer dump runs the graph ONNX Runtime optimized at ORT_ENABLE_EXTENDED (its QDQ fusions, without
the NCHWc / NHWC layout changes of ORT_ENABLE_ALL, which move no integer), with every value exposed
as an output and optimizations then disabled so nothing else changes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "tests/data/documents"
OUT = ROOT / "tests/data/reference/sumo"


def optimized_all_outputs(path: Path):
    """(session over every value of the EXTENDED-optimized graph, its input name, the value names that
    also exist in the original graph, in node order)."""
    original = onnx.load(str(path))
    orig_values = {o for n in original.graph.node for o in n.output}
    with tempfile.TemporaryDirectory() as tmp:
        opt_path = os.path.join(tmp, "opt.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        so.optimized_model_filepath = opt_path
        ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        model = onnx.load(opt_path)
    graph = model.graph
    existing = {o.name for o in graph.output}
    names = []
    for node in graph.node:
        for name in node.output:
            if name in orig_values and name not in names:
                names.append(name)
                if name not in existing:
                    graph.output.append(onnx.ValueInfoProto(name=name))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return sess, sess.get_inputs()[0].name, names


def dump_layers(models: Path, out: Path) -> None:
    from sumoocr.det import det_input_size, preprocess
    from sumoocr.rec import crop_line
    from sumoocr.ocr import SumoOCR

    out.mkdir(parents=True, exist_ok=True)
    page = cv2.imread(str(DOCS / "sumo/invoice.png"), cv2.IMREAD_COLOR)
    h, w = page.shape[:2]
    nh, nw = det_input_size(h, w, 640.0 / max(h, w), 6.0e6)
    det_in = preprocess(page, nh, nw)
    ocr = SumoOCR(model_dir=str(models), threads=1)
    quads = ocr._detect(page)
    crops = [c for c in (crop_line(page, q, 40) for q in quads[:12]) if c is not None]
    rec_inputs = []
    for c in crops[:6]:
        x = c.astype(np.float32).transpose(2, 0, 1)[None] * (2.0 / 255.0) - 1.0
        rec_inputs.append(x.astype(np.float32))
    for model, inputs in (("det", [det_in]), ("rec", rec_inputs)):
        sess, in_name, names = optimized_all_outputs(models / f"{model}.onnx")
        arrays = {}
        for k, x in enumerate(inputs):
            outs = sess.run(None, {in_name: x})
            by_name = {o.name: v for o, v in zip(sess.get_outputs(), outs)}
            arrays[f"in.{k}"] = x
            for i, name in enumerate(names):
                arrays[f"v.{k}.{i}"] = by_name[name]
        np.savez(out / f"{model}.npz", **arrays)
        (out / f"{model}.json").write_text(json.dumps({"input": in_name, "runs": len(inputs), "values": names}))
        size = sum(a.nbytes for a in arrays.values()) / 1e6
        print(f"{model}: {len(inputs)} runs x {len(names)} values, {size:.1f} MB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--what", default="layers,imaging,pipeline")
    a = ap.parse_args()
    what = set(a.what.split(","))
    if "layers" in what:
        dump_layers(a.models, OUT / "layers")
    if "imaging" in what:
        dump_imaging(OUT / "imaging")
    if "pipeline" in what:
        dump_pipeline(a.models, OUT / "pipeline")
    return 0


def dump_imaging(out: Path) -> None:  # filled in below
    raise NotImplementedError


def dump_pipeline(models: Path, out: Path) -> None:  # filled in below
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
