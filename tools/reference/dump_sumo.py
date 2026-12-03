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
_models_dir: Path = Path()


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
        global _models_dir
        _models_dir = a.models
        dump_imaging(a.models, OUT / "imaging")
    if "pipeline" in what:
        dump_pipeline(a.models, OUT / "pipeline")
    return 0


def _prob_maps(models: Path):
    """The detector's probability maps for the test pages (as SumoOCR._detect_at computes them)."""
    from sumoocr.det import det_input_size, preprocess
    from sumoocr.ocr import SumoOCR
    ocr = SumoOCR(model_dir=str(models), threads=1)
    maps = []
    for name in ("sumo/invoice.png", "page_two_column.png", "page_skewed.png", "page_chinese.png"):
        img = cv2.imread(str(DOCS / name), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        nh, nw = det_input_size(h, w, ocr._det_scale(h, w), ocr.max_det_pixels)
        maps.append(ocr.det(preprocess(img, nh, nw))[0, 0])
    return maps


def dump_imaging(models: Path, out: Path) -> None:
    """Fixtures for the OpenCV ports the pipeline uses, each on real data from the test pages plus
    random cases: findContours / minAreaRect / boxPoints / fillPoly + mean on DB maps, the 2 x 2
    dilation, getPerspectiveTransform, warpPerspective (linear and cubic, replicate) on line crops,
    and 3-channel resizes (linear, area) and blobFromImage."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261203)
    a = {}
    # ---- DB post-processing geometry
    maps = _prob_maps(_models_dir)
    for k, prob in enumerate(maps):
        bits = (prob > 0.3).astype(np.uint8)
        dil = cv2.dilate(bits, np.ones((2, 2), np.uint8))
        a[f"db.prob.{k}"] = prob
        a[f"db.bits.{k}"] = bits
        a[f"db.dil.{k}"] = dil
        cnts, _ = cv2.findContours(dil, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        a[f"db.cnt.{k}"] = np.concatenate([c.reshape(-1, 2) for c in cnts]).astype(np.int32)
        a[f"db.cntlen.{k}"] = np.array([len(c) for c in cnts], np.int32)
        rects, boxes, scores, masks = [], [], [], []
        H, W = prob.shape
        for c in cnts:
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
            rects.append([cx, cy, rw, rh, ang])
            pts = cv2.boxPoints(((cx, cy), (rw, rh), ang))
            boxes.append(pts)
            xmin = int(np.clip(np.floor(pts[:, 0].min()), 0, W - 1))
            xmax = int(np.clip(np.ceil(pts[:, 0].max()), 0, W - 1))
            ymin = int(np.clip(np.floor(pts[:, 1].min()), 0, H - 1))
            ymax = int(np.clip(np.ceil(pts[:, 1].max()), 0, H - 1))
            mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
            q = pts.copy()
            q[:, 0] -= xmin
            q[:, 1] -= ymin
            cv2.fillPoly(mask, [q.astype(np.int32)], 1)
            scores.append(cv2.mean(prob[ymin:ymax + 1, xmin:xmax + 1], mask)[0])
            masks.append(int(mask.sum()))
        a[f"db.rect.{k}"] = np.array(rects, np.float32)
        a[f"db.box.{k}"] = np.array(boxes, np.float32)
        a[f"db.score.{k}"] = np.array(scores, np.float64)
        a[f"db.maskarea.{k}"] = np.array(masks, np.int64)
    # random blobs with holes, single pixels and lines
    for k in range(6):
        h, w = int(rng.integers(20, 120)), int(rng.integers(20, 160))
        noise = rng.random((h, w))
        img = (cv2.GaussianBlur(noise.astype(np.float32), (0, 0), 1.0 + k) > 0.5).astype(np.uint8)
        img[rng.random((h, w)) < 0.01] ^= 1
        a[f"blob.img.{k}"] = img
        cnts, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        a[f"blob.cnt.{k}"] = np.concatenate([c.reshape(-1, 2) for c in cnts]).astype(np.int32) if cnts else np.zeros((0, 2), np.int32)
        a[f"blob.cntlen.{k}"] = np.array([len(c) for c in cnts], np.int32)
        a[f"blob.rect.{k}"] = np.array([[*r[0], *r[1], r[2]] for r in (cv2.minAreaRect(c) for c in cnts)], np.float32).reshape(-1, 5)
    # fillPoly on random quads, partly outside the mask
    polys, sizes, fills = [], [], []
    for k in range(200):
        mw, mh = int(rng.integers(3, 60)), int(rng.integers(3, 40))
        q = np.stack([rng.uniform(-6, mw + 6, 4), rng.uniform(-6, mh + 6, 4)], 1).astype(np.float32)
        q = q[np.argsort(np.arctan2(q[:, 1] - q[:, 1].mean(), q[:, 0] - q[:, 0].mean()))]
        mask = np.zeros((mh, mw), np.uint8)
        cv2.fillPoly(mask, [q.astype(np.int32)], 1)
        polys.append(q.astype(np.int32))
        sizes.append([mw, mh])
        fills.append(mask.ravel())
    a["poly.pts"] = np.array(polys, np.int32)
    a["poly.size"] = np.array(sizes, np.int32)
    a["poly.mask"] = np.concatenate(fills)
    # ---- line crops: perspective transforms and warps
    from sumoocr.ocr import SumoOCR
    ocr = SumoOCR(model_dir=str(_models_dir), threads=1)
    page = cv2.imread(str(DOCS / "sumo/invoice.png"), cv2.IMREAD_COLOR)
    quads = ocr._detect(page)[:40]
    cases = []
    for q in quads:
        q = q.astype(np.float32)
        x0, y0 = max(0, int(np.floor(q[:, 0].min())) - 1), max(0, int(np.floor(q[:, 1].min())) - 1)
        x1 = min(page.shape[1], int(np.ceil(q[:, 0].max())) + 2)
        y1 = min(page.shape[0], int(np.ceil(q[:, 1].max())) + 2)
        cases.append((page[y0:y1, x0:x1], q - np.array([x0, y0], np.float32)))
    for k in range(60):
        h, w = int(rng.integers(8, 70)), int(rng.integers(20, 300))
        img = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), (3, 3), 0)
        q = np.array([[1, 1], [w - 2, 1], [w - 2, h - 2], [1, h - 2]], np.float32) + rng.normal(0, 2.5, (4, 2)).astype(np.float32)
        cases.append((img, q))
    for k, (img, q) in enumerate(cases):
        w_q = max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[2] - q[3]))
        h_q = max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2]))
        f = 40 / h_q
        ow, oh = max(1, int(round(w_q * f))), max(1, int(round(h_q * f)))
        dst = np.array([[0, 0], [ow, 0], [ow, oh], [0, oh]], np.float32)
        M = cv2.getPerspectiveTransform(q, dst)
        a[f"warp.src.{k}"] = np.ascontiguousarray(img)
        a[f"warp.quad.{k}"] = q
        a[f"warp.size.{k}"] = np.array([ow, oh], np.int32)
        a[f"warp.m.{k}"] = M
        a[f"warp.lin.{k}"] = cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a[f"warp.cub.{k}"] = cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    a["warp.count"] = np.array(len(cases))
    # ---- 3-channel resizes and the detector blob
    for k in range(24):
        h, w = int(rng.integers(4, 90)), int(rng.integers(4, 140))
        img = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), (3, 3), 0)
        nw, nh = int(rng.integers(1, 160)), int(rng.integers(1, 100))
        if k % 4 == 0:
            nw, nh = max(1, w // 2), max(1, h // 2)
        a[f"rs.src.{k}"] = img
        a[f"rs.lin.{k}"] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        a[f"rs.area.{k}"] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    from sumoocr.det import det_input_size, preprocess
    h, w = page.shape[:2]
    nh, nw = det_input_size(h, w, ocr._det_scale(h, w), ocr.max_det_pixels)
    a["blob.size"] = np.array([nw, nh], np.int32)
    a["blob.out"] = preprocess(page, nh, nw)
    np.savez_compressed(out / "imaging.npz", **a)
    print(f"imaging: {len(a)} arrays, {sum(v.nbytes for v in a.values()) / 1e6:.1f} MB")


def dump_pipeline(models: Path, out: Path) -> None:  # filled in below
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
