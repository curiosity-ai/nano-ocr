"""Records the inputs and outputs of the detection-area functions as the Python pipeline calls them on the corpus:
tests/fixtures/detection/<doc>/index.json + NNNNN_<func>.npz (+ g<k>.npz, each page image the functions saw, once).

Wrapped (monkeypatched) while Converter(models, threads=1) converts every document of tests/data, exactly as
trace_models.py ran it, so the det.onnx / refine.onnx runs are the ones recorded in tests/fixtures/trace/<doc>/ (each
call records the index of its first run of that model; the C# tests replay those runs and check the feeds):

  Detector.__call__ / Detector.region     lines (centre, H, score, box)
  split_gutters / split_aligned / split_channels
  Refiner.__call__                        (centre, H) in and out
  crop.crop_line_geo / crop_line_geo_hi   crop (sha1 of the float32 bytes; the first ones in full), x0, sx, the
                                          dual-polarity flag logged, FORCE_FLIP, and the hi crop
  crop.ink_map called by the pipeline itself (math boxes), rules.find_rules, pipeline._deskew, pipeline._math_pieces

  python tools/reference/dump_detection.py [docs...] [--models DIR] [--out DIR]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
FULL_CROPS = 25   # crops stored in full per document (the rest as hashes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "detection"))
    ap.add_argument("--data", default=os.path.join(DOTNET, "tests", "data"))
    a = ap.parse_args()
    docs = a.docs or sorted(os.path.join(a.data, f) for f in os.listdir(a.data))

    from myna_ocr import crop as C, detect as D, pipeline as P, refine as R, rules as RU

    st = {"dir": None, "seq": 0, "index": [], "grays": {}, "keep": [], "det": 0, "ref": 0, "crops": 0, "in_strip": 0}

    def gkey(g):
        k = st["grays"].get(id(g))
        if k is None:
            k = f"g{len(st['grays'])}"
            st["grays"][id(g)] = k
            st["keep"].append(g)
            np.savez_compressed(os.path.join(st["dir"], k + ".npz"), g=np.ascontiguousarray(g))
        return k

    def rec(func, meta, **arrays):
        if st["dir"] is None:
            return
        seq = st["seq"]; st["seq"] += 1
        fn = f"{seq:05d}_{func}.npz"
        np.savez_compressed(os.path.join(st["dir"], fn), **arrays)
        st["index"].append(dict(seq=seq, func=func, file=fn, **meta))

    def lines_arrays(prefix, lines):
        cen = [np.asarray(ln.centre, np.float32).reshape(-1, 2) for ln in lines]
        return {f"{prefix}centre": np.concatenate(cen) if cen else np.zeros((0, 2), np.float32),
                f"{prefix}npts": np.array([len(c) for c in cen], np.int64),
                f"{prefix}H": np.array([float(ln.H) for ln in lines], np.float64),
                f"{prefix}score": np.array([float(ln.score) for ln in lines], np.float64),
                f"{prefix}box": np.array([np.asarray(ln.box, np.float32)[:4] for ln in lines], np.float32).reshape(-1, 4)}

    # ---- the detector: count det.onnx runs through _at
    at0 = D.Detector._at

    def at(self, gray, long_side):
        st["det"] += 1
        return at0(self, gray, long_side)
    D.Detector._at = at

    call0, region0 = D.Detector.__call__, D.Detector.region

    def det_call(self, gray):
        r0 = st["det"]
        out = call0(self, gray)
        rec("detector", {"gray": gkey(gray), "det_run": r0, "det_runs": st["det"] - r0}, **lines_arrays("", out))
        return out

    def det_region(self, gray, box):
        r0 = st["det"]
        out = region0(self, gray, box)
        rec("region", {"gray": gkey(gray), "det_run": r0, "det_runs": st["det"] - r0, "box": [float(v) for v in box[:4]]},
            **lines_arrays("", out))
        return out
    D.Detector.__call__, D.Detector.region = det_call, det_region

    for name in ("split_gutters", "split_aligned", "split_channels"):
        f0 = getattr(P, name)

        def wrap(gray, lines, _f=f0, _n=name):
            out = _f(gray, lines)
            rec(_n, {"gray": gkey(gray)}, **lines_arrays("in_", lines), **lines_arrays("out_", out))
            return out
        setattr(P, name, wrap)

    # ---- the refine net
    rcall0 = R.Refiner.__call__

    def ref_call(self, gray, lines_cen_H):
        r0 = st["ref"]
        sess0 = self.sess

        class Count:
            def run(self_, names, feed):
                st["ref"] += 1
                return sess0.run(names, feed)
        self.sess = Count()
        try:
            out = rcall0(self, gray, lines_cen_H)
        finally:
            self.sess = sess0
        cin = [np.asarray(c, np.float32).reshape(-1, 2) for c, _ in lines_cen_H]
        cout = [np.asarray(c, np.float32).reshape(-1, 2) for c, _ in out]
        rec("refine", {"gray": gkey(gray), "ref_run": r0, "ref_runs": st["ref"] - r0},
            in_centre=np.concatenate(cin) if cin else np.zeros((0, 2), np.float32), in_npts=np.array([len(c) for c in cin], np.int64),
            in_H=np.array([float(h) for _, h in lines_cen_H], np.float64),
            out_centre=np.concatenate(cout) if cout else np.zeros((0, 2), np.float32), out_H=np.array([float(h) for _, h in out], np.float64))
        return out
    R.Refiner.__call__ = ref_call

    # ---- crops
    def crop_meta(gray, centre, H, out, x0, sx, extra):
        k = st["crops"]; st["crops"] += 1
        arrays = dict(centre=np.asarray(centre, np.float32).reshape(-1, 2), H=np.float64(float(H)), x0=np.float64(x0), sx=np.float64(sx),
                      shape=np.array(out.shape, np.int64), cand=np.bool_(C.CAND_LOG[-1] if C.CAND_LOG else False),
                      flip=np.bool_(C.FORCE_FLIP[0]), sha=np.frombuffer(hashlib.sha1(np.ascontiguousarray(out, np.float32).tobytes()).digest(), np.uint8))
        if k < FULL_CROPS:
            arrays["crop"] = np.ascontiguousarray(out, np.float32)
        arrays.update(extra)
        return arrays

    geo0, geohi0 = C.crop_line_geo, C.crop_line_geo_hi

    def crop_geo(gray, centre, H):
        out, x0, sx = geo0(gray, centre, H)
        rec("crop_geo", {"gray": gkey(gray)}, **crop_meta(gray, centre, H, out, x0, sx, {}))
        return out, x0, sx

    def crop_geo_hi(gray, centre, H, hi):
        (out, x0, sx), lazy = geohi0(gray, centre, H, hi)
        v = lazy.get()
        rec("crop_geo_hi", {"gray": gkey(gray), "hi": int(hi)},
            **crop_meta(gray, centre, H, out, x0, sx, {"hi_shape": np.array(v.shape, np.int64),
                                                        "hi_sha": np.frombuffer(hashlib.sha1(np.ascontiguousarray(v, np.float32).tobytes()).digest(), np.uint8)}))
        return (out, x0, sx), lazy
    C.crop_line_geo, C.crop_line_geo_hi = crop_geo, crop_geo_hi

    strip0, ink0 = C.strip_ink, C.ink_map

    def strip_ink(gray, centre, H):
        st["in_strip"] += 1
        try:
            return strip0(gray, centre, H)
        finally:
            st["in_strip"] -= 1

    def ink_map(strip):
        out = ink0(strip)
        if not st["in_strip"]:
            rec("ink_map", {"flip": bool(C.FORCE_FLIP[0])}, strip=np.ascontiguousarray(strip), out=out)
        return out
    C.strip_ink, C.ink_map = strip_ink, ink_map

    # ---- rules, deskew, math pieces
    fr0 = P.find_rules

    def find_rules(gray, unit, seg_boxes=None):
        hr, vr = fr0(gray, unit, seg_boxes)
        sb = np.zeros((0, 4), np.float32) if seg_boxes is None else np.asarray(seg_boxes, np.float32).reshape(-1, 4)
        rec("find_rules", {"gray": gkey(gray), "unit": float(unit), "seg_none": seg_boxes is None}, seg_boxes=sb, hr=hr, vr=vr)
        return hr, vr
    P.find_rules = find_rules

    dk0 = P._deskew

    def deskew(gray):
        out, ang = dk0(gray)
        rec("deskew", {"gray": gkey(gray), "angle": float(ang), "out": gkey(out) if ang else None})
        return out, ang
    P._deskew = deskew

    mp0 = P._math_pieces

    def math_pieces(ink, lines):
        out = mp0(ink, lines)
        rec("math_pieces", {"lines": [list(map(float, l_)) for l_ in lines], "pieces": [list(map(int, p)) for p in out]},
            ink=np.ascontiguousarray(ink, np.float32))
        return out
    P._math_pieces = math_pieces

    from myna_ocr import Converter
    conv = Converter(a.models, threads=1)
    for doc in docs:
        name = os.path.splitext(os.path.basename(doc))[0]
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        st.update(dir=d, seq=0, index=[], grays={}, keep=[], det=0, ref=0, crops=0)
        n = sum(1 for _ in conv.convert(doc))
        st["dir"] = None
        json.dump(st["index"], open(os.path.join(d, "index.json"), "w"), indent=0)
        counts = {}
        for e in st["index"]:
            counts[e["func"]] = counts.get(e["func"], 0) + 1
        print(f"{name}: {n} pages, det runs {st['det']}, refine runs {st['ref']}, {counts}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
