"""Fixtures for the math area (Math/): runs the real pipeline over tests/data and records the inputs and outputs of
mathread.MathReader.read, mathv1.MathV1.detect / read, and the pipeline's math helpers (_prose_form, _apply_math,
_inline_plain, _math_line, _inl_feats, _inl_gate, mathv1.math_content), into tests/fixtures/math/<doc>/.

  python tools/reference/dump_math.py [docs...] [--models DIR] [--out DIR]

Per document:
  calls.json      every recorded call, in order: {"fn": ..., args..., "out": ...}
  chars_<k>.npz   a text layer's Chars arrays (tight, size, origin, flags, generated, invisible) + chars_<k>.json (text, font)
  arr_<k>.npz     arrays of one call (a detector page, a reader crop and its ink map)
Also writes pure.json: the pure string helpers over synthetic inputs (latex strings, OCR line texts, characters x fonts).

--gt-native: instead, runs the text-layer documents with glyphtree.neighbours breaking distance ties toward the lower
node index -- what native/gtnb.c (the released helper) does, and what the C# port does -- where the NumPy fallback's
np.argpartition leaves ties to its selection algorithm (which on this machine is x86-simd-sort's AVX-512 argselect, so
the fallback's choice among equal distances depends on the CPU).  It records the GlyphTree runs this makes
(math/<doc>/gtnative/: index.json + npz, the trace format) and MathReader.read's calls (calls.json there).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))

S = {"dir": None, "calls": [], "chars": {}, "arr": 0}


def _f(v):
    return [float(x) for x in np.asarray(v, np.float64).ravel()]


def _chars_ref(chars):
    k = S["chars"].get(id(chars))
    if k is None:
        k = len(S["chars"])
        S["chars"][id(chars)] = k
        S.setdefault("keep", []).append(chars)   # keep alive so id() stays unique
        np.savez_compressed(os.path.join(S["dir"], f"chars_{k}.npz"),
                            tight=np.asarray(chars.tight, np.float32).reshape(-1, 4), size=np.asarray(chars.size, np.float32),
                            origin=np.asarray(chars.origin, np.float32).reshape(-1, 2), flags=np.asarray(chars.flags, np.int64),
                            generated=np.asarray(chars.generated, bool), invisible=np.asarray(chars.invisible, bool))
        with open(os.path.join(S["dir"], f"chars_{k}.json"), "w", encoding="utf-8") as fh:
            json.dump({"text": list(chars.text), "font": list(chars.font)}, fh, ensure_ascii=True)
    return k


def _arrays(**a):
    k = S["arr"]; S["arr"] += 1
    np.savez_compressed(os.path.join(S["dir"], f"arr_{k}.npz"), **a)
    return k


def _rec(d):
    if S["dir"] is not None:
        S["calls"].append(d)


def _seg(s):
    return {"text": s.text, "words": [w for _, w in s.words], "chars": [list(map(int, wc)) for wc in s.chars]}


def install():
    from myna_ocr import mathread as MR, mathv1 as MV, pipeline as P

    read0 = MR.MathReader.read

    def read(self, chars, ids, rules, box, force=False):
        k = _chars_ref(chars) if S["dir"] is not None else -1
        rec = {"fn": "MathReader.read", "chars": k, "ids": [int(i) for i in ids],
               "rules": [_f(r) for r in np.asarray(rules, np.float32).reshape(-1, 4)], "box": _f(np.asarray(box, np.float32)[:4]),
               "box32": isinstance(box, np.ndarray) and box.dtype == np.float32, "force": bool(force), "page_mathy": bool(MR.PAGE_MATHY)}
        forms, text = read0(self, chars, ids, rules, box, force)
        rec["out"] = {"forms": [[[int(c) for c in m], l] for m, l in forms], "text": [int(i) for i in text]}
        _rec(rec)
        return forms, text

    MR.MathReader.read = read

    det0 = MV.MathV1.detect

    def detect(self, gray, thr=(0.2, 2.0), nms=0.5):
        out = det0(self, gray, thr, nms)
        if S["dir"] is not None:
            _rec({"fn": "MathV1.detect", "arr": _arrays(gray=gray), "thr": list(map(float, thr)), "nms": float(nms),
                  "out": [[float(v) for v in z[:5]] + [int(z[5])] for z in out]})
        return out

    MV.MathV1.detect = detect

    rd0 = MV.MathV1.read

    def mread(self, gray_crop, ink_map):
        seen = {}

        def im(g):
            r = ink_map(g)
            seen["g"], seen["ink"] = np.array(g), np.array(r)
            return r

        out = rd0(self, gray_crop, im)
        if S["dir"] is not None:
            _rec({"fn": "MathV1.read", "arr": _arrays(gray=np.ascontiguousarray(gray_crop), ink_map_in=seen["g"], ink=seen["ink"]),
                  "out": [out[0], float(out[1]), list(out[2])]})
        return out

    MV.MathV1.read = mread

    pf0 = P._prose_form

    def prose_form(form, chars, fnt):
        r = pf0(form, chars, fnt)
        _rec({"fn": "_prose_form", "chars": _chars_ref(chars), "form": [[int(c) for c in form[0]], form[1]],
              "fnt": bool(fnt), "page_mathy": bool(MR.PAGE_MATHY), "out": bool(r)})
        return r

    P._prose_form = prose_form

    am0 = P._apply_math

    def apply_math(segs, bl, forms, chars, display):
        before = {int(si): _seg(segs[si]) for si in bl.segs}
        am0(segs, bl, forms, chars, display)
        _rec({"fn": "_apply_math", "chars": _chars_ref(chars), "bl_segs": [int(s) for s in bl.segs], "segs": before,
              "forms": [[[int(c) for c in m], l] for m, l in forms], "display": bool(display),
              "out": {int(si): segs[si].text for si in bl.segs}})

    P._apply_math = apply_math

    def simple(name, mod=P, conv=lambda a: list(a)):
        f0 = getattr(mod, name)

        def w(*a):
            r = f0(*a)
            _rec({"fn": name, "args": conv(a), "out": r})
            return r

        setattr(mod, name, w)

    simple("_inline_plain")
    simple("_math_line")
    simple("_v1_math")

    if1 = P._inl_feats

    def inl_feats(sc, conf, latex, covered, core, lexall, sg, idx, n_box, n_disp, cues, x0, y0, x1, y1):
        r = if1(sc, conf, latex, covered, core, lexall, sg, idx, n_box, n_disp, cues, x0, y0, x1, y1)
        _rec({"fn": "_inl_feats", "args": {"sc": float(sc), "conf": float(conf), "latex": latex, "covered": list(covered), "core": list(core),
                                           "lexall": bool(lexall), "sg_conf": float(sg.conf), "sg_nwords": len(sg.words),
                                           "sg_size": float(sg.size) if sg.size is not None else None,
                                           "idx": [int(i) for i in idx], "n_box": int(n_box), "n_disp": int(n_disp), "cues": int(cues),
                                           "x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1)},
              "out": [float(v) for v in r]})
        return r

    P._inl_feats = inl_feats

    ig0 = P._inl_gate

    def inl_gate(fv):
        r = ig0(fv)
        _rec({"fn": "_inl_gate", "args": [float(v) for v in fv], "out": float(r)})
        return r

    P._inl_gate = inl_gate


def pure(out_path):
    """The string helpers over synthetic inputs, independent of the corpus."""
    from myna_ocr import mathread as MR, mathv1 as MV, pipeline as P, glyphtree as G, mathtree as MT
    lat = [r"\frac{a}{b}", r"x^{2}+y^{2}=z^{2}", r"\operatorname{Introduction}", r"\text{The quick brown fox}", "1999", "12.5",
           "(a)", "iv.", "word", r"\mathrm{word}", r"\alpha", r"a_{i}", "a-b", "abc", "x y z", r"\sqrt{2}", r"\mathbf{Table} 1",
           r"\int_{0}^{1} f(x) dx", r"\sum_{i=1}^{n} i", "ab cd", r"\text{if} x>0", r"\mathcal{L}", "", " ", "A", "Ab", "(12)",
           r"\{ x \}", r"f ( x ) = \sin x", r"\mathsf{Header Text}", r"\textbf{Chapter} \textit{One}", "e^{i \\pi}+1=0"]
    texts = ["x = 1", "The quick brown fox jumps", "a ≤ b", "π r^2", "α" * 210, "no math here", "→", "E = mc²", "3 × 4"]
    fonts = ["", "CMMI10", "CMR10", "LMRoman10-Regular", "Times-Roman", "CMSY10", "XYZ+CMEX10", "ArialMT", "Helvetica-Bold",
             "SFRM1000", "ecrm1000", "STIXTwoMath-Regular", "NimbusRomNo9L-Regu", "MSBM10", "TeXGyreTermesX-Italic"]
    chars = ["=", "+", "<", ">", "|", "~", "¬", "a", "α", "∑", "𝑥", "𝟙", "∫", "(", "1", "-", "−", "∈", "ϵ", "ǫ", "→", "", " "]
    d = {"inline_plain": [[s, P._inline_plain(s)] for s in lat],
         "math_content": [[s, MV.math_content(s)] for s in lat],
         "detokenize": [[t, MV.detokenize(t)] for t in [["\\alpha", "x"], ["\\frac", "{", "a", "}"], ["a", "b"], ["\\int", "_", "0"], ["\\sum", "\\limits"]]],
         "math_line": [[t, P._math_line(t)] for t in texts],
         "font_bucket": [[f, G.font_bucket(f), G.font_family(f)] for f in fonts],
         "looks_math": []}
    for pm in (False, True):
        MR.PAGE_MATHY = pm
        for f in fonts:
            for c in chars:
                d["looks_math"].append([c, f, pm, MR.looks_math(c, f)])
    MR.PAGE_MATHY = False
    d["is_tex_text_font"] = [[f, MR.is_tex_text_font(f)] for f in fonts]
    d["latex_sym"] = [[c, v, MT.latex_sym(c, v)] for c in ["a", "{", "α", "∑", "1", "ab", "Γ", "\\", "…", "ℝ"] for v in range(4)]
    d["join"] = [[p, MT._join(p)] for p in [["\\alpha", "x"], ["\\alpha", "\\beta"], ["a", "b"], ["\\frac{a}{b}", "c"], ["\\mathbb{R}", "x"]]]
    # np.exp of float32 (the detector's sigmoid) and Pillow's bilinear resize of uint8 images (both readers' inputs)
    from PIL import Image
    rng = np.random.default_rng(7)
    xs = np.concatenate([(rng.standard_normal(20000) * 10).astype(np.float32),
                         np.array([0, -0.0, 1, -1, 88.7, 88.73, -87.5, -103.9, -104, 1e-30, -1e-30, np.inf, -np.inf], np.float32)])
    arr = {"exp_x": xs, "exp_y": np.exp(xs)}
    sizes = [((37, 23), (64, 40)), ((300, 120), (96, 41)), ((50, 50), (50, 17)), ((50, 50), (13, 50)), ((1700, 2200), (791, 1024)),
             ((5, 3), (768, 80)), ((640, 90), (768, 103)), ((100, 1), (16, 128))]
    d["pil"] = []
    for k, ((w, h), (ow, oh)) in enumerate(sizes):
        img = rng.integers(0, 256, (h, w), dtype=np.uint8) if k % 2 == 0 else \
            np.clip(np.add.outer(np.arange(h) * 3, np.arange(w) * 2) % 256 + rng.integers(-8, 8, (h, w)), 0, 255).astype(np.uint8)
        arr[f"pil_in_{k}"] = img
        arr[f"pil_out_{k}"] = np.asarray(Image.fromarray(img).resize((ow, oh), Image.BILINEAR))
        d["pil"].append([k, ow, oh])
    np.savez_compressed(os.path.join(os.path.dirname(out_path), "pure.npz"), **arr)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=True, indent=0)


def _neighbours_lower_index(b, h):
    """glyphtree._neighbours_np with ties at the K-th place broken toward the lower index (= native/gtnb.c)."""
    from myna_ocr import glyphtree as G
    K, K_NEAR, K_LEFT = G.K, G.K_NEAR, G.K_LEFT
    n = len(b)
    nb = np.tile(np.arange(n)[:, None], (1, K)).astype(np.int64)
    nbm = np.zeros((n, K), bool)
    kind = np.zeros((n, K, 2), np.float32)
    if n <= 1:
        return nb, nbm, kind
    hh = np.maximum(h, 0.5)
    for i in range(n):
        bi = b[i]
        gx = np.maximum(0, np.maximum(b[:, 0] - bi[2], bi[0] - b[:, 2]))
        gy = np.maximum(0, np.maximum(b[:, 1] - bi[3], bi[1] - b[:, 3]))
        d_near = np.hypot(gx, gy) + 0.001 * np.abs(b[:, 0] - bi[0])
        voverlap = (np.minimum(b[:, 3], bi[3]) - np.maximum(b[:, 1], bi[1])) > -0.1 * hh[i]
        d_left = np.where(voverlap & (b[:, 0] < bi[0]), np.maximum(0, bi[0] - b[:, 2]), np.inf)
        sel = np.zeros((n, 2), bool)
        for kk, (dist, take) in enumerate(((d_near, K_NEAR), (d_left, K_LEFT))):
            dist = dist.copy(); dist[i] = np.inf
            m = min(take, n - 1)
            cand = np.argsort(dist, kind="stable")[:m]
            cand = cand[np.isfinite(dist[cand])]
            sel[cand, kk] = True
        cols = np.nonzero(sel.any(1))[0][:K]
        nb[i, :len(cols)] = cols; nbm[i, :len(cols)] = True; kind[i, :len(cols)] = sel[cols]
    return nb, nbm, kind


class _RecSess:
    def __init__(self, inner, out_dir):
        self.inner, self.out_dir = inner, out_dir

    def run(self, names, feeds, *a):
        out = self.inner.run(names, feeds, *a)
        onames = list(names) if names else [o.name for o in self.inner.get_outputs()]
        seq = S["seq"]; S["seq"] += 1
        arrays = {f"in.{k}": np.asarray(v) for k, v in feeds.items()}
        arrays["in.src"] = np.array([0], np.int64)   # the multi-task model's task input (glyphtree.onnx = src 0)
        arrays.update({f"out.{n}": np.asarray(v) for n, v in zip(onames, out)})
        fn = f"{seq:05d}_glyphtree_mt.npz"
        np.savez_compressed(os.path.join(self.out_dir, fn), **arrays)
        S["index"].append({"seq": seq, "file": fn, "model": "glyphtree_mt.onnx"})
        return out

    def __getattr__(self, k):
        return getattr(self.inner, k)


def gt_native(docs, models, out):
    from myna_ocr import glyphtree as G, mathread as MR
    G.neighbours = _neighbours_lower_index
    install()
    read1 = MR.MathReader.read

    def read(self, *a, **k):
        if not isinstance(self.sess, _RecSess):
            self.sess = _RecSess(self.sess, S["gt"])
        self.sess.out_dir = S["gt"]
        return read1(self, *a, **k)

    MR.MathReader.read = read
    from myna_ocr import Converter
    conv = Converter(models, threads=1)
    for doc in docs:
        name = os.path.splitext(os.path.basename(doc))[0]
        if not os.path.exists(os.path.join(out, name, "calls.json")) or '"MathReader.read"' not in open(os.path.join(out, name, "calls.json")).read():
            continue
        d = os.path.join(out, name, "gtnative")
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        S.update(dir=d, gt=d, calls=[], chars={}, arr=0, keep=[], seq=0, index=[])
        for _index, _page in conv.convert(doc):
            pass
        S["dir"] = None
        calls = [c for c in S["calls"] if c["fn"] == "MathReader.read"]
        with open(os.path.join(d, "calls.json"), "w", encoding="utf-8") as fh:
            json.dump(calls, fh, ensure_ascii=True)
        with open(os.path.join(d, "index.json"), "w") as fh:
            json.dump(S["index"], fh, indent=0)
        print(name, "gtnative:", len(calls), "reads,", S["seq"], "GlyphTree runs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "math"))
    ap.add_argument("--gt-native", action="store_true")
    a = ap.parse_args()
    data = os.environ.get("NANO_DOCUMENTS") or os.path.join(DOTNET, "tests", "data")
    docs = a.docs or sorted(os.path.join(data, f) for f in os.listdir(data))
    os.makedirs(a.out, exist_ok=True)
    if a.gt_native:
        gt_native(docs, a.models, a.out)
        return
    pure(os.path.join(a.out, "pure.json"))
    install()
    from myna_ocr import Converter
    conv = Converter(a.models, threads=1)
    for doc in docs:
        name = os.path.splitext(os.path.basename(doc))[0]
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        S.update(dir=d, calls=[], chars={}, arr=0, keep=[])
        for _index, _page in conv.convert(doc):
            pass
        S["dir"] = None
        with open(os.path.join(d, "calls.json"), "w", encoding="utf-8") as fh:
            json.dump(S["calls"], fh, ensure_ascii=True)
        from collections import Counter
        print(name, dict(Counter(c["fn"] for c in S["calls"])), flush=True)


if __name__ == "__main__":
    main()
