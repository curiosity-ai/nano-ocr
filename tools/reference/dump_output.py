"""Fixtures for the Output/ (render.py, export.py) and Marks/ (shrike) ports: tests/fixtures/output/.

Runs the real pipeline over tests/data (or the documents given) and records, per document <doc>:

  <doc>/render.json   every page_html call the pipeline makes: the Page as it was at the call, and the HTML returned
  <doc>/pages.json    every final Page (all Seg / Block fields), page_html of it, block_text of every block, and
                      page_json(page, k) serialised exactly as cli.py writes it (json.dumps(ensure_ascii=False, indent=1))
  <doc>/marks.json    every shrike detect() call (the extract_page result it read, features, predictions, spans) and
                      every mark_html() call (input HTML, spans, output)
  <doc>/gray_<k>.npy  the page image cli.py hands SearchablePDF / overlay (cli._page_images)
  <doc>/jpeg_<k>.jpg  cv2.imencode(".jpg", gray, quality 80): the image stream SearchablePDF embeds
  <doc>/searchable.pdf  SearchablePDF().add(gray, page) for every page, then save()
  <doc>/overlay_<k>.png overlay(page, gray) as cli.py writes it, and overlay_<k>.npy (the RGB array)
  vocab.json          render.VOCAB (sorted): the lexicon word set hyphen_join consults

  /home/user/pyref/bin/python tools/reference/dump_output.py [docs...] [--models DIR] [--out DIR]
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def _f(v):
    return float(v)


def _box(b):
    a = np.asarray(b)
    return {"dtype": str(a.dtype), "v": [float(x) for x in a.reshape(-1)]}


def _words(ws):
    return [[_box(b), t] for b, t in ws]


def seg_json(s):
    return {"text": s.text, "box": _box(s.box), "size": _f(s.size), "size_type": type(s.size).__name__,
            "bold": _f(s.bold), "quarter": int(s.quarter), "words": _words(s.words), "source": s.source,
            "conf": _f(s.conf), "conf_type": type(s.conf).__name__, "line": int(s.line),
            "chars": [[int(c) for c in w] for w in s.chars], "wloose": [_box(b) for b in s.wloose],
            "wspaced": None if s.wspaced is None else _words(s.wspaced), "hw": bool(s.hw),
            "alt": None if s.alt is None else [s.alt[0], _words(s.alt[1])], "alt_conf": _f(s.alt_conf), "wg": s.wg}


def page_json_(p):
    return {"width": int(p.width), "height": int(p.height), "source": p.source, "rotation": int(p.rotation),
            "html": p.html, "dpi": _f(p.dpi), "segs": [seg_json(s) for s in p.segs],
            "blocks": [{"label": b.label, "segs": [int(i) for i in b.segs], "box": _box(b.box), "html": b.html}
                       for b in p.blocks]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "output"))
    a = ap.parse_args()
    data = os.path.join(DOTNET, "tests", "data")
    if not os.path.isdir(data):
        data = "/home/user/nano-ocr/dotnet/tests/data"
    docs = a.docs or sorted(os.path.join(data, f) for f in os.listdir(data))

    import cv2
    from myna_ocr import pipeline, render, cli
    from myna_ocr import shrike
    import importlib
    sdet = importlib.import_module("myna_ocr.shrike.detect")
    sapply = importlib.import_module("myna_ocr.shrike.apply")
    from myna_ocr.export import page_json, SearchablePDF, overlay

    st = {"render": None, "marks": None}

    real_ph = render.page_html

    def rec_page_html(page):
        before = page_json_(page)
        out = real_ph(page)
        if st["render"] is not None:
            st["render"].append({"page": before, "html": out})
        return out

    render.page_html = rec_page_html
    pipeline.page_html = rec_page_html

    real_extract = sdet.extract_page
    real_feats = sdet.page_features
    real_predict = None

    def rec_extract(pdf_path, index=0, raw=None):
        p = real_extract(pdf_path, index, raw=raw)
        if st["marks"] is not None:
            st["marks"]["detect"][-1]["extract"] = json.loads(json.dumps(p, default=_f))
        return p

    def rec_feats(words, rules, wh, with_rules=False):
        X = real_feats(words, rules, wh, with_rules)
        if st["marks"] is not None:
            st["marks"]["detect"][-1]["features"] = X
            st["marks"]["detect"][-1]["features_in"] = json.loads(json.dumps({"words": words, "rules": rules, "wh": wh}, default=_f))
        return X

    sdet.extract_page = rec_extract
    sdet.page_features = rec_feats
    real_detect = sdet.detect

    def rec_detect(pdf_path, pages=None, model=None, mode="auto", dpi=200, lang="eng", words=None, raw=None):
        if st["marks"] is not None:
            st["marks"]["detect"].append({"pages": pages, "mode": mode, "raw_rules_empty":
                                          bool(raw and pages and raw.get(pages[0]) is not None and "rules" in raw[pages[0]]
                                               and not raw[pages[0]]["rules"])})
        out = real_detect(pdf_path, pages, model, mode, dpi, lang, words, raw)
        if st["marks"] is not None:
            st["marks"]["detect"][-1]["spans"] = out
        return out

    real_mark_html = sapply.mark_html

    def rec_mark_html(html, spans, replace=True):
        out = real_mark_html(html, spans, replace)
        if st["marks"] is not None:
            st["marks"]["mark_html"].append({"html": html, "spans": spans, "out": out})
        return out

    shrike.detect = rec_detect
    shrike.mark_html = rec_mark_html

    conv = pipeline.Converter(a.models, threads=1)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(sorted(render.VOCAB or ()), f, ensure_ascii=False)
    for doc in docs:
        name = os.path.splitext(os.path.basename(doc))[0]
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        for fn in os.listdir(d):
            os.remove(os.path.join(d, fn))
        st["render"] = []
        st["marks"] = {"detect": [], "mark_html": []}
        pages = [p for _, p in conv.convert(doc)]
        st_render, st_marks = st["render"], st["marks"]
        st["render"] = st["marks"] = None
        for p in pages:   # cli.py: an image that declares no resolution keeps 0 (no --dpi)
            pass
        out_pages = []
        for k, p in enumerate(pages):
            out_pages.append({"page": page_json_(p), "page_html": real_ph(p),
                              "block_text": [render.block_text(p, b.segs) for b in p.blocks],
                              "page_json": json.dumps(page_json(p, k), ensure_ascii=False, indent=1),
                              "doc_json": None})
        # the CLI's whole-document JSON, as written
        doc_json = json.dumps({"file": str(doc), "pages": [page_json(p, k) for k, p in enumerate(pages)]},
                              ensure_ascii=False, indent=1)
        with open(os.path.join(d, "render.json"), "w", encoding="utf-8") as f:
            json.dump(st_render, f, ensure_ascii=False)
        with open(os.path.join(d, "pages.json"), "w", encoding="utf-8") as f:
            json.dump({"file": str(doc), "doc_json": doc_json, "pages": out_pages}, f, ensure_ascii=False)
        with open(os.path.join(d, "marks.json"), "w", encoding="utf-8") as f:
            json.dump(st_marks, f, ensure_ascii=False, default=_f)
        w = SearchablePDF()
        for k, (p, g) in enumerate(zip(pages, cli._page_images(doc, pipeline.DPI, 0))):
            np.save(os.path.join(d, f"gray_{k}.npy"), np.ascontiguousarray(g))
            H, W = int(p.height), int(p.width)
            gg = g if g.shape[:2] == (H, W) else cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", np.ascontiguousarray(gg), [cv2.IMWRITE_JPEG_QUALITY, 80])
            with open(os.path.join(d, f"jpeg_{k}.jpg"), "wb") as f:
                f.write(jpg.tobytes())
            np.save(os.path.join(d, f"resized_{k}.npy"), np.ascontiguousarray(gg))
            ov = overlay(p, g)
            cv2.imwrite(os.path.join(d, f"overlay_{k}.png"), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
            np.save(os.path.join(d, f"overlay_{k}.npy"), np.ascontiguousarray(ov))
            w.add(g, p)
        w.save(os.path.join(d, "searchable.pdf"))
        print(f"{name}: {len(pages)} pages, {len(st_render)} page_html calls, {len(st_marks['detect'])} detect, "
              f"{len(st_marks['mark_html'])} mark_html", flush=True)


if __name__ == "__main__":
    main()
