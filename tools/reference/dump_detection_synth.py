"""Synthetic pages for the detection branches the corpus does not reach (dump_detection.py covers the corpus): very large
type (Detector._extra's half-scale pass), light type on dark panels (the inverted pass), tiny type (the larger-scale
re-read), Detector.region, tight two-column and dense pages (split_gutters / split_aligned / split_channels), a heavily
inked skewed page (_deskew's 100 000-point sample), crops with FORCE_FLIP and light type on mid grey, ruled tables with
bands and more than MAX_RULES rules, stacked display equations (_math_pieces).

Writes tests/fixtures/detection_synth/<case>/: index.json + NNNNN_<func>.npz in dump_detection.py's format, the page
images g<k>.npz, and runs.json + runs/NNNNN_<model>.npz (every onnxruntime run, trace_models.py's format).

  python tools/reference/dump_detection_synth.py [--models DIR] [--out DIR]
"""
import argparse
import hashlib
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
WORDS = ("the quick brown fox jumps over a lazy dog while seven wizards quietly judge boxing matches near "
         "the old harbour and every morning the market opens before sunrise with fresh bread and coffee").split()


def text_page(w, h, lines, bg=255):
    """lines: [(x, y, size, text, fill)] drawn with Pillow's FreeType default font."""
    im = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(im)
    for x, y, size, text, fill in lines:
        d.text((x, y), text, font=ImageFont.load_default(size=size), fill=fill)
    return np.array(im)


def columns(w, h, rows, left_end, right_start, size, y0, dy, rng, n_words=14, shift=None, ends=None):
    """Two columns of text lines with level baselines: the left one clipped at left_end (or ends[i] for row i), the
    right one starting at right_start (shifted by shift[i] px down for row i)."""
    left = text_page(w, h, [(60, y0 + dy * i, size, words(rng, n_words), 0) for i in range(rows)])
    right = text_page(w, h, [(right_start, y0 + dy * i + (shift[i] if shift else 0), size, words(rng, n_words), 0) for i in range(rows)])
    page = np.full((h, w), 255, np.uint8)
    for i in range(rows):
        e = ends[i] if ends else left_end
        ya, yb = max(0, y0 + dy * i - 2), min(h, y0 + dy * (i + 1) - 2)
        page[ya:yb, :e] = left[ya:yb, :e]
    page[:, right_start:] = np.minimum(page[:, right_start:], right[:, right_start:])
    return page


def words(rng, n):
    return " ".join(rng.choice(WORDS, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "detection_synth"))
    a = ap.parse_args()
    cv2.setNumThreads(1)
    from myna_ocr import crop as C, detect as D, pipeline as P, refine as R, rules as RU
    rng = np.random.default_rng(7)

    st = {}

    def start(case):
        d = os.path.join(a.out, case)
        os.makedirs(os.path.join(d, "runs"), exist_ok=True)
        for f in os.listdir(d):
            if f.endswith(".npz") or f.endswith(".json"):
                os.remove(os.path.join(d, f))
        for f in os.listdir(os.path.join(d, "runs")):
            os.remove(os.path.join(d, "runs", f))
        st.update(dir=d, seq=0, index=[], runs=[], grays={}, keep=[])

    def finish():
        json.dump(st["index"], open(os.path.join(st["dir"], "index.json"), "w"), indent=0)
        json.dump(st["runs"], open(os.path.join(st["dir"], "runs.json"), "w"), indent=0)
        print(os.path.basename(st["dir"]), {f: sum(1 for e in st["index"] if e["func"] == f) for f in sorted({e["func"] for e in st["index"]})},
              "runs", len(st["runs"]), flush=True)

    class Rec:
        def __init__(self, sess, model):
            self.sess, self.model = sess, model

        def run(self, names, feed):
            out = self.sess.run(names, feed)
            n = len(st["runs"])
            fn = f"{n:05d}_{self.model[:-5]}.npz"
            outs = [o.name for o in self.sess.get_outputs()] if names is None else names
            arrays = {f"in.{k}": np.asarray(v) for k, v in feed.items()}
            arrays.update({f"out.{k}": np.asarray(v) for k, v in zip(outs, out)})
            np.savez_compressed(os.path.join(st["dir"], "runs", fn), **arrays)
            st["runs"].append({"seq": n, "file": "runs/" + fn, "model": self.model})
            return out

    def gkey(g):
        k = st["grays"].get(id(g))
        if k is None:
            k = f"g{len(st['grays'])}"
            st["grays"][id(g)] = k
            st["keep"].append(g)
            np.savez_compressed(os.path.join(st["dir"], k + ".npz"), g=np.ascontiguousarray(g))
        return k

    def rec(func, meta, **arrays):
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

    det = D.Detector(os.path.join(a.models, "det.onnx"), 1)
    det.sess = Rec(det.sess, "det.onnx")
    ref = R.Refiner(os.path.join(a.models, "refine.onnx"), 1)
    ref.sess = Rec(ref.sess, "refine.onnx")

    def detect(g, func="detector", box=None):
        r0 = sum(1 for r in st["runs"] if r["model"] == "det.onnx")
        out = det(g) if box is None else det.region(g, box)
        r1 = sum(1 for r in st["runs"] if r["model"] == "det.onnx")
        meta = {"gray": gkey(g), "det_run": r0, "det_runs": r1 - r0}
        if box is not None:
            meta["box"] = [float(v) for v in box]
        rec(func, meta, **lines_arrays("", out))
        return out

    def splits(g, lines):
        for name in ("split_gutters", "split_aligned", "split_channels"):
            out = getattr(D, name)(g, lines)
            rec(name, {"gray": gkey(g)}, **lines_arrays("in_", lines), **lines_arrays("out_", out))

    def crops(g, lines, flips=(False, True)):
        for flip in flips:
            C.FORCE_FLIP[0] = flip
            try:
                for ln in lines:
                    C.CAND_LOG.clear()
                    out, x0, sx = C.crop_line_geo(g, ln.centre, ln.H)
                    rec("crop_geo", {"gray": gkey(g)}, centre=np.asarray(ln.centre, np.float32), H=np.float64(ln.H), x0=np.float64(x0),
                        sx=np.float64(sx), shape=np.array(out.shape, np.int64), cand=np.bool_(C.CAND_LOG[-1]), flip=np.bool_(flip),
                        sha=np.frombuffer(hashlib.sha1(np.ascontiguousarray(out, np.float32).tobytes()).digest(), np.uint8), crop=out)
            finally:
                C.FORCE_FLIP[0] = False

    def refine(g, lines):
        r0 = sum(1 for r in st["runs"] if r["model"] == "refine.onnx")
        inp = [(ln.centre, ln.H) for ln in lines]
        out = ref(g, inp)
        r1 = sum(1 for r in st["runs"] if r["model"] == "refine.onnx")
        cin = [np.asarray(c, np.float32).reshape(-1, 2) for c, _ in inp]
        cout = [np.asarray(c, np.float32).reshape(-1, 2) for c, _ in out]
        rec("refine", {"gray": gkey(g), "ref_run": r0, "ref_runs": r1 - r0},
            in_centre=np.concatenate(cin), in_npts=np.array([len(c) for c in cin], np.int64), in_H=np.array([h for _, h in inp], np.float64),
            out_centre=np.concatenate(cout), out_H=np.array([h for _, h in out], np.float64))

    def rules(g, unit, seg_boxes=None):
        RU._CACHE.clear()
        hr, vr = RU.find_rules(g, unit, seg_boxes)
        sb = np.zeros((0, 4), np.float32) if seg_boxes is None else np.asarray(seg_boxes, np.float32).reshape(-1, 4)
        rec("find_rules", {"gray": gkey(g), "unit": float(unit), "seg_none": seg_boxes is None}, seg_boxes=sb, hr=hr, vr=vr)

    def deskew(g):
        out, ang = P._deskew(g)
        rec("deskew", {"gray": gkey(g), "angle": float(ang), "out": gkey(out) if ang else None})

    # 1. very large type over a few lines (half-scale pass), with small type too (the big-line merge after a re-read)
    start("big_title")
    lines = [(80, 60, 260, "Grand Title", 0)] + [(80, 420 + 40 * i, 22, words(rng, 9), 0) for i in range(12)]
    lines += [(80, 1000 + 16 * i, 9, words(rng, 14), 0) for i in range(40)]
    g = text_page(1700, 2200, lines)
    out = detect(g)
    splits(g, out)
    refine(g, out[:40])
    crops(g, out[:6])
    finish()

    # 2. light type on dark panels (inverted pass), light type on mid grey (crop's light-on-mid rule)
    start("dark_panels")
    g = text_page(1600, 2000, [(60, 60 + 44 * i, 30, words(rng, 8), 0) for i in range(8)])
    g[500:1500, 0:1600] = 35
    g[1600:1900, 100:1500] = 150
    im = Image.fromarray(g); d = ImageDraw.Draw(im)
    for i in range(14):
        d.text((80, 540 + 66 * i), words(rng, 7), font=ImageFont.load_default(size=40), fill=235)
    for i in range(4):
        d.text((140, 1620 + 66 * i), words(rng, 7), font=ImageFont.load_default(size=40), fill=250)
    g = np.array(im)
    out = detect(g)
    crops(g, out)
    refine(g, out)
    finish()

    # 3. tiny type in two columns 6 px apart (joined lines, >= 200 of them: split_channels); Detector.region on part of it
    start("tiny_type")
    g = columns(2400, 3000, 210, 1180, 1186, 8, 50, 13, rng, n_words=48)
    out = detect(g)
    detect(g, "region", (100.0, 300.5, 1300.2, 1700.9))
    detect(g, "region", (2390.0, 10.0, 2500.0, 40.0))
    splits(g, out)
    finish()

    # 4. two columns 20 px apart with level baselines (joined lines: split_gutters) under a full-width heading
    start("two_columns")
    g = columns(1700, 2200, 36, 830, 850, 30, 140, 52, rng, n_words=16)
    g[:100] = text_page(1700, 100, [(60, 40, 40, "A full width heading over both columns of this page", 0)])
    out = detect(g)
    splits(g, out)
    finish()

    # 4b. columns 40 px apart, three rows 25 px apart (joined lines among separate ones: split_aligned)
    start("aligned")
    ends = [760] * 30
    for i in (12, 13, 14):
        ends[i] = 775
    g = columns(1700, 2200, 30, 760, 800, 30, 140, 52, rng, n_words=16, ends=ends)
    out = detect(g)
    splits(g, out)
    finish()

    # 5. a heavily inked page turned by 2.3 degrees: _deskew samples 100 000 of its ink points
    start("deskew_heavy")
    ls = [(40, 30 + 42 * i, 36, words(rng, 12), 0) for i in range(52)]
    g = text_page(1700, 2250, ls)
    g = cv2.dilate(255 - g, np.ones((2, 2), np.uint8)); g = 255 - g
    M = cv2.getRotationMatrix2D((850, 1125), 2.3, 1.0)
    g = cv2.warpAffine(g, M, (1700, 2250), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    deskew(g)
    g2 = cv2.warpAffine(text_page(1300, 1000, ls[:20]), cv2.getRotationMatrix2D((650, 500), -1.6, 1.0), (1300, 1000),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    deskew(g2)
    deskew(text_page(900, 700, ls[:10]))
    finish()

    # 6. ruled tables: thin and thick rules, bands, more than MAX_RULES short rules, rules inside text boxes
    start("rules")
    g = np.full((2200, 1700), 255, np.uint8)
    for i in range(12):
        cv2.line(g, (100, 200 + 60 * i), (1600, 200 + 60 * i), 0, 2)
    for x in (100, 500, 900, 1300, 1600):
        cv2.line(g, (x, 200), (x, 860), 0, 2)
    g[950:990, 100:1600] = 30          # a band: its two long edges
    g[1000:1700, 40:70] = 40            # a vertical band
    for i in range(23):
        for j in range(16):
            cv2.line(g, (60 + 100 * j, 1050 + 28 * i), (140 + 100 * j, 1050 + 28 * i), 0, 1)
    seg = np.array([[90, 190, 1610, 215], [300, 1040, 700, 1065], [30, 1100, 80, 1500]], np.float32)
    rules(g, 20.0)
    rules(g, 20.0, seg)
    big = cv2.resize(g, (3400, 4400), interpolation=cv2.INTER_NEAREST)
    rules(big, 40.0, seg * 2)
    rules(g[:600, :500].copy(), 8.0)
    finish()

    # 7. stacked display equations, side by side (_math_pieces); ink from crop.ink_map
    start("math_pieces")
    eq = text_page(900, 320, [(30, 20, 44, "a + b = c", 0), (30, 120, 44, "x^2 - y^2 = (x-y)(x+y)", 0), (30, 220, 44, "e = m c^2", 0),
                             (640, 40, 44, "(1)", 0), (640, 230, 44, "(2)", 0)])
    cv2.line(eq, (30, 200), (600, 200), 0, 3)
    ink = C.ink_map(eq)
    for lines_ in ([(30.0, 20.0, 260.0, 70.0), (30.0, 120.0, 520.0, 170.0), (30.0, 220.0, 260.0, 270.0)],
                   [(30.0, 20.0, 260.0, 70.0), (30.0, 120.0, 520.0, 170.0)], [(30.0, 20.0, 600.0, 300.0)]):
        out = P._math_pieces(ink, lines_)
        rec("math_pieces", {"lines": [list(map(float, l_)) for l_ in lines_], "pieces": [list(map(int, p)) for p in out]}, ink=ink)
    for flip in (False, True):
        C.FORCE_FLIP[0] = flip
        rec("ink_map", {"flip": flip}, strip=eq, out=C.ink_map(eq))
        C.FORCE_FLIP[0] = False
    finish()
    dump_numpy(os.path.join(os.path.dirname(a.out), "detection_numpy"))


def dump_numpy(out):
    """numpy behaviours Detection/NpDet.cs reproduces: float32 exp, interp (also on non-increasing xp), arange,
    default_rng(0).choice(n, 100000, replace=False)."""
    rng = np.random.default_rng(11)
    os.makedirs(out, exist_ok=True)
    x = np.concatenate([rng.normal(0, 4, 20000), rng.uniform(-110, 95, 20000), [0.0, -0.0, 88.72, 88.73, -103.9, -104.0, 1e-8, -1e-8, 30.5, -30.5]]).astype(np.float32)
    arrays = {"exp_x": x, "exp_y": np.exp(x)}
    xp = np.sort(rng.uniform(0, 100, 40)).astype(np.float32)
    xp[10] = xp[11]; xp[20], xp[21] = xp[21], xp[20]     # a repeated and a decreasing knot
    fp = rng.uniform(0, 50, 40).astype(np.float32)
    q = np.arange(-5, 106, 0.37).astype(np.float32)
    arrays.update(interp_xp=xp, interp_fp=fp, interp_q=q, interp_y=np.interp(q, xp, fp),
                  interp_one=np.array([np.interp(float(v), xp, fp) for v in q[::7]]))
    for k, (a0, a1, st) in enumerate([(-5.0, 5.01, 0.25), (-1.25 - 0.25, -1.25 + 0.251, 0.05), (2.2 - 0.25, 2.2 + 0.251, 0.05), (-5.0 - 0.25, -5.0 + 0.251, 0.05)]):
        arrays[f"arange{k}"] = np.arange(a0, a1, st)
        arrays[f"arange{k}_args"] = np.array([a0, a1, st])
    for n in (100001, 150000, 193184, 400000):
        c = np.sort(np.random.default_rng(0).choice(n, 100000, replace=False))
        arrays[f"choice{n}"] = c
    np.savez_compressed(os.path.join(out, "numpy.npz"), **arrays)


if __name__ == "__main__":
    sys.exit(main())
