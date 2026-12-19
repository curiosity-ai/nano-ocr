"""SLANet_plus table structure (NanoOcrOptions.SlaNet): the reference for the C# table stage (Tables/SlaNet*.cs).

The reference is the Python prototype in tools/slanet (slanet.py, myna_slanet.py), run as its recommended configuration:
Myna's own table blocks (no fragment merge), crop padded by 0.5 median line heights, segment pieces as OCR units, the
drift-tolerant matcher, empty rows dropped, the gate.  For every table block the hook reads it records

  <out>/<doc>.json   per table: the block's segments, the crop rectangle, tokens, cell boxes (page px), the units (boxes,
                     texts), the matcher's cells, the HTML before / after the empty-row drop, Myna's HTML, the gate; and
                     per page the prototype's final HTML (render(..., "piece", True, "aligned", True))
  <out>/<doc>.npz    per table k: x_k (the model input), loc_k and probs_k (onnxruntime's outputs)

and, with --crops FILE (lines IMAGE[:x0,y0,x1,y1]), model-only cases <out>/crops/<i>.npz: the gray crop, x, loc, probs
(onnxruntime) and the decoded tokens and boxes.

    python tools/reference/dump_slanet.py [--out DIR] [--onnx MODEL] [--crops FILE] [DOCUMENT ...]

The default documents are tests/data/*; the default model is src/NanoOcr.Models/SlaNet/slanet_plus.onnx.  Research data
(OmniDocBench pages) may be dumped to a local folder for the extra-corpus test; never commit what it writes.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
MYNA_SRC = os.environ.get("MYNA_OCR_SRC") or os.path.normpath(os.path.join(DOTNET, "..", "myna-ocr"))  # a checkout of the upstream Myna OCR repository
sys.path.insert(0, MYNA_SRC)
sys.path.insert(0, os.path.join(DOTNET, "tools", "slanet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "slanet"))
    ap.add_argument("--onnx", default=os.path.join(DOTNET, "src", "NanoOcr.Models", "SlaNet", "slanet_plus.onnx"))
    ap.add_argument("--models", default=(os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models")))
    ap.add_argument("--crops", default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.environ["SLANET_ONNX"] = a.onnx
    import slanet as SL
    import myna_slanet as MS
    from myna_ocr import pipeline as P

    os.makedirs(a.out, exist_ok=True)
    if a.crops:
        net = SL.SLANet("ort", 1, a.onnx)
        os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)
        for i, spec in enumerate(l.strip() for l in open(a.crops) if l.strip()):
            path, _, box = spec.partition(":")
            g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if box:
                x0, y0, x1, y1 = map(int, box.split(","))
                g = g[y0:y1, x0:x1]
            g = np.ascontiguousarray(g)
            x, ori = SL.preprocess(g)
            loc, probs = net.raw(x)
            toks, boxes, sc = SL.decode(loc, probs, ori)
            np.savez_compressed(os.path.join(a.out, "crops", f"{i:02d}.npz"), gray=g, x=x, loc=loc, probs=probs,
                                boxes=boxes.astype(np.float32), score=np.float32(sc))
            json.dump({"tokens": toks}, open(os.path.join(a.out, "crops", f"{i:02d}.json"), "w"))
            print(f"crop {i:02d} {g.shape[1]}x{g.shape[0]} steps {loc.shape[1]} tokens {len(toks)}", flush=True)

    docs = a.docs or [os.path.join(DOTNET, "tests", "data", f) for f in sorted(os.listdir(os.path.join(DOTNET, "tests", "data")))]
    conv = P.Converter(a.models, threads=a.threads)
    hook = MS.Hook(conv, merge="none", pad=0.5, threads=1)
    hook.net = SL.SLANet("ort", 1, a.onnx)
    raws = []
    orig_raw = hook.net.raw

    def raw(x):
        loc, probs = orig_raw(x)
        raws.append((x, loc, probs))
        return loc, probs
    hook.net.raw = raw

    orig_read = hook.read
    reads = []

    def read(bl, segs):
        g = hook.gray
        H, W = g.shape[:2]
        lh = float(np.median([segs[i].box[3] - segs[i].box[1] for i in bl.segs])) if bl.segs else 10.0
        p = hook.pad * lh
        rect = [max(0, int(bl.box[0] - p)), max(0, int(bl.box[1] - p)), min(W, int(np.ceil(bl.box[2] + p))), min(H, int(np.ceil(bl.box[3] + p)))]
        orig_read(bl, segs)
        reads.append((tuple(sorted(bl.segs)), rect, [float(v) for v in bl.box[:4]], (W, H)))
    hook.read = read

    # The stage as the C# port places it: at the end of _blocks, in the frame the page is read in (the prototype's
    # render() fills cells after the page is assembled, with the segments mapped back to the page: the same on an
    # upright page, not on a turned or deskewed one).
    frame = {}
    C = type(conv)
    hooked_blocks = C._blocks

    def _blocks(self_, gray, segs, t, layer=None):
        blocks = hooked_blocks(self_, gray, segs, t, layer)
        for bl in blocks:
            st = hook.stash.get(tuple(sorted(bl.segs)))
            if bl.label != "table" or not bl.html or st is None or not len(st[1]):
                continue
            us = MS.units(segs, bl.segs, "piece")
            cbx, obx = [list(map(float, b)) for b in st[1]], [list(map(float, u[0])) for u in us]
            m = SL.match_aligned(st[0], cbx, obx)
            for c in m:
                m[c] = SL.reading_order([us[j][0] for j in m[c]], m[c])
            h = SL.drop_empty_rows(SL.html(st[0], m, [MS.unit_text(segs, u) for u in us]))
            frame[(frame_page[0], tuple(sorted(bl.segs)))] = (h, bool(MS.use_slanet(bl.html, h)))
        return blocks
    C._blocks = _blocks
    frame_page = [0]

    from myna_ocr import render as R

    def page_level(h):
        # what render.page_html does to the whole page after joining the blocks, which the stage's table goes through
        out = h.translate(R._LIG_EXPAND)
        if R.TXTFIX:
            out = R._JUNK_HAN.sub(R._junk_han, out)
        if R.CJK_JOIN:
            out = R._CJK_SP.sub("", out)
        return out

    def frame_render(page, pi):
        import re
        tbl = [bl for bl in page.blocks if bl.label == "table" and bl.html]
        spans = [m.span() for m in re.finditer(r"<table.*?</table>", page.html, flags=re.S)]
        assert len(spans) == len(tbl)
        out, last = [], 0
        for bl, (s0, s1) in zip(tbl, spans):
            r = frame.get((pi, tuple(sorted(bl.segs))))
            if r is None or not r[1]:
                continue
            out += [page.html[last:s0], page_level(r[0])]
            last = s1
        return "".join(out) + page.html[last:]

    for f in docs:
        stem = os.path.splitext(os.path.basename(f))[0]
        hook.stash.clear()
        raws.clear()
        reads.clear()
        frame.clear()
        frame_page[0] = 0
        pages, page_of = [], []
        for _, p in conv.convert(f):
            page_of += [len(pages)] * (len(reads) - len(page_of))
            pages.append(p)
            frame_page[0] = len(pages)
        tables, arrays = [], {}
        for k, ((key, rect, box, size), (x, loc, probs)) in enumerate(zip(reads, raws)):
            arrays[f"x_{k}"], arrays[f"loc_{k}"], arrays[f"probs_{k}"] = x, loc, probs
            toks, boxes, sc, _ = hook.stash[key]
            tables.append({"page": page_of[k], "segs": list(key), "rect": rect, "box": box, "frame": list(size), "tokens": toks,
                           "boxes": boxes.astype(np.float32).tolist(), "score": sc})
        out_pages = []
        for pi, page in enumerate(pages):
            tbl = [bl for bl in page.blocks if bl.label == "table" and bl.html]
            blocks = []
            for bl in tbl:
                key = tuple(sorted(bl.segs))
                st = hook.stash.get(key)
                if st is None or not len(st[1]):
                    continue
                toks, boxes, sc, _ = st
                us = MS.units(page.segs, bl.segs, "piece")
                texts = [MS.unit_text(page.segs, u) for u in us]
                cbx, obx = [list(map(float, b)) for b in boxes], [list(map(float, u[0])) for u in us]
                m = SL.match_aligned(toks, cbx, obx)
                for c in m:
                    m[c] = SL.reading_order([us[j][0] for j in m[c]], m[c])
                h = SL.html(toks, m, texts)
                hd = SL.drop_empty_rows(h)
                blocks.append({"segs": [int(i) for i in bl.segs], "units": [[float(v) for v in u[0]] for u in us],
                               "unit_seg": [int(u[1]) for u in us], "unit_words": [u[2] for u in us], "texts": texts,
                               "match": {str(c): v for c, v in m.items()}, "html": h, "html_dropped": hd,
                               "myna_html": bl.html, "gate": bool(MS.use_slanet(bl.html, hd))})
            final, n = MS.render(page, hook.stash, "piece", True, "aligned", True)
            out_pages.append({"html": page.html, "final_html": final, "frame_html": frame_render(page, pi), "replaced": n,
                              "tables": blocks})
        json.dump({"source": os.path.abspath(f), "tables": tables, "pages": out_pages}, open(os.path.join(a.out, stem + ".json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        if arrays:
            np.savez_compressed(os.path.join(a.out, stem + ".npz"), **arrays)
        print(f"{stem}: {len(tables)} tables read, replaced {[p['replaced'] for p in out_pages]}", flush=True)


if __name__ == "__main__":
    main()
