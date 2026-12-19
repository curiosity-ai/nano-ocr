"""Synthetic fixtures for the Output/ and Marks/ ports, covering branches the 15-document corpus never reaches
(run dump_output.py first: the shrike and mark cases start from its corpus pages). Writes tests/fixtures/output/:

  synth_render.json   random pages (hyphens, soft hyphens, URLs, numbered / bulleted lists, headings in several sizes,
                      CJK spacing, Han junk, ligatures, characters to escape, non-BMP text, RTL words, odd boxes)
                      -> page_html, block_text per block, page_json text
  synth_shrike.json   words + rules (the corpus pages' extract_page results, plus strokes drawn through / under random
                      runs of words, table-like parallels, coloured and dashed strokes) -> features, probabilities,
                      predictions, spans (detect._page_spans)
  synth_mark.json     HTML / Markdown + spans -> mark_markdown / mark_html output (exact, fuzzy, glued, short spans,
                      pre-existing marks, links, tables)
  synth_overlay.json  overlay() of synthetic pages: boxes partly or wholly off the page, every label colour, unknown and
                      non-ASCII labels, line thickness 1-3
  synth_pdf.json      SearchablePDF over synthetic pages (any script, every quarter, odd boxes) with small random
                      images: the bytes (base64) and the inputs

  /home/user/pyref/bin/python tools/reference/dump_output_synth.py [--out DIR] [--seed N]
"""
import argparse
import base64
import glob
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dump_output import page_json_  # noqa: E402

DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))

TOKENS = ["the", "word", "inter-", "national", "certifi-", "cates", "N-", "fertilization", "TREC-", "8", "4-", "N",
          "Stroh-", "Heu", "ex-", "ample", "co\u00ad", "operate", "pre\u00ad", "Vious", "https://example.com/a/",
          "b/c.html", "www.foo.", "org/x", "see", "http://x.y/", "z.", "1.", "(a)", "iv.", "a)", "(12)", "x)", "\u2022",
          "A&B", "<tag>", "\"q\"", "it's", "\ufb01ne", "\ufb02ow", "\ufb03x", "\u4e2d \u6587", "\u65e5\u672c \u8a9e",
          "\u4e00\u4e00\u4e00\u4e00\u4e00\u4e00\u4e00\u4e00\u4e00", "\u4e00 \u4e01 \u4e02 \u4e03 \u4e04 \u4e05 \u4e06 \u4e07",
          "\u3042 \u3044", "\U0001d400\U0001d401-", "\U0001d402", "caf\u00e9", "\u0645\u0631\u062d\u0628\u0627", "123",
          "abc-", "Def", "x-", "y", "2-", "3", "5-", "a1", "\u0130stanbul", "\u017fs", "\u212a", "  padded  ", "",
          "tab\tsep", "end.", "end,", "q;", "(p)", "--", "-", "\u00ad", "\u2013", "\u00bd", "\u2160", "\u0660\u0661"]
LABELS = ["text", "text", "text", "heading", "list", "list", "caption", "footnote", "code", "table", "figure",
          "equation", "page_furniture", "form"]


def synth_render(rng, n):
    from myna_ocr import render
    from myna_ocr.document import Page, Seg, Block
    from myna_ocr.export import page_json
    out = []
    for _ in range(n):
        segs = []
        nseg = rng.randint(1, 30)
        line = 0
        for i in range(nseg):
            if rng.random() < 0.6:
                line += 1
            text = " ".join(rng.choice(TOKENS) for _ in range(rng.randint(1, 4)))
            x0, y0 = rng.uniform(-50, 1500), rng.uniform(-50, 2000)
            box = np.array([x0, y0, x0 + rng.uniform(-30, 600), y0 + rng.uniform(-5, 60)], np.float32)
            words = [(np.array([x0 + k, y0, x0 + k * 20 - rng.uniform(-40, 40), y0 + 10], np.float32), w)
                     for k, w in enumerate(text.split(" "))]
            # Seg.size / Seg.conf are Python floats; the C# Seg holds float32, so these stay float32-representable here
            # (the corpus has doubles: see the report on Document.cs)
            size = float(np.float32(rng.choice([0.0, 10.0, 12.0, 12.5, 18.0, 24.0, 30.0, 11.04, rng.uniform(5, 40)])))
            segs.append(Seg(text=text, box=box, size=size, quarter=rng.choice([0, 0, 0, 1, 2, 3, -1]), words=words,
                            source=rng.choice(["text", "ocr"]), conf=float(np.float32(rng.choice([1.0, rng.random(), 0.99995, 0.12345]))),
                            line=line))
        blocks = []
        idx = list(range(nseg))
        while idx:
            k = rng.randint(1, min(5, len(idx)))
            ids, idx = idx[:k], idx[k:]
            if rng.random() < 0.2:
                rng.shuffle(ids)
            lab = rng.choice(LABELS)
            html = None
            if lab == "table" and rng.random() < 0.7:
                html = "<table><tr><td>a&amp;b</td></tr></table>"
            boxes = np.array([segs[i].box for i in ids], np.float32)
            blocks.append(Block(lab, ids, np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()],
                                                   np.float32), html))
        if rng.random() < 0.1:
            blocks.append(Block("text", [], np.array([0, 0, 1, 1], np.float32)))
        page = Page(width=rng.randint(100, 3000), height=rng.randint(100, 3000), segs=segs, blocks=blocks,
                    source=rng.choice(["text", "ocr", "hybrid"]), rotation=rng.choice([0, 90, 180, 270]),
                    dpi=rng.choice([0.0, 72.0, 144.0, 300.0, 217.39]))
        page.html = render.page_html(page)
        out.append({"page": page_json_(page), "page_html": page.html,
                    "block_text": [render.block_text(page, b.segs) for b in page.blocks],
                    "page_json": json.dumps(page_json(page, rng.randint(0, 9), rng.choice([None, None, 96.0])), ensure_ascii=False, indent=1)})
    return out


def _w(w):
    d = dict(w)
    d["chars"] = [list(c) for c in d.get("chars", [])]
    d["color"] = list(d["color"])
    return d


def _r(r):
    d = dict(r)
    d["color"] = list(d["color"])
    return d


def synth_shrike(rng, out_dir, model_path):
    from myna_ocr.shrike.detect import _page_spans, load_model
    from myna_ocr.shrike.features import page_features
    model = load_model(model_path)
    bases = []
    for f in sorted(glob.glob(os.path.join(out_dir, "*", "marks.json"))):
        for call in json.load(open(f))["detect"]:
            if "extract" in call:
                bases.append(call["extract"])
    cases = []
    for base in bases:
        W, H = base["wh"]
        words = [dict(w, color=tuple(w["color"]), chars=[tuple(c) for c in w["chars"]]) for w in base["words"]]
        rules0 = [dict(r, color=tuple(r["color"])) for r in base["rules"]]
        for variant in range(12):
            rules = [dict(r) for r in rules0] if variant % 3 else []
            ws = [dict(w) for w in words]
            for _ in range(rng.randint(0, 25)):
                if not ws:
                    break
                i = rng.randrange(len(ws))
                j = min(len(ws) - 1, i + rng.randint(0, 6))
                run = [w for w in ws[i:j + 1] if w["line"] == ws[i]["line"]]
                x0, x1 = run[0]["x0"] - rng.uniform(-2, 3), run[-1]["x1"] + rng.uniform(-3, 3)
                y0, y1 = run[0]["y0"], run[0]["y1"]
                h = y1 - y0
                kind = rng.choice(["strike", "under", "under", "far", "table"])
                rel = {"strike": rng.uniform(0.3, 0.7), "under": rng.uniform(0.8, 1.2), "far": rng.uniform(-0.5, 2.0),
                       "table": 1.1}[kind]
                thick = rng.choice([0.5, 0.8, 1.0, 1.5, 3.0])
                cy = y0 + rel * h
                col = rng.choice([(0, 0, 0), (0, 0, 0), (255, 0, 0), (0, 0, 255), (120, 120, 120), (250, 250, 250)])
                r = dict(x0=x0, x1=x1, y0=cy - thick / 2, y1=cy + thick / 2, thick=thick, color=col,
                         kind=rng.choice(["path", "rect"]), dash=rng.choice([0, 0, 0, 1]))
                rules.append(r)
                if kind == "table":
                    for k in range(1, 4):
                        rules.append(dict(r, y0=r["y0"] + k * 1.4 * h, y1=r["y1"] + k * 1.4 * h))
            if variant == 5:
                for w in ws[::7]:
                    w["link"] = True
                    w["img"] = 1
            if variant == 7:
                for w in ws[::5]:
                    w["glue_left"] = True
                    w["glue_right"] = rng.random() < 0.5
            X = page_features(ws, rules, (W, H))
            probs = [[model.strike.prob(x), model.under.prob(x)] for x in X]
            preds = model.predict(X)
            spans = _page_spans(rng.randint(0, 3), ws, rules, (W, H), model)
            cases.append({"words": [_w(w) for w in ws], "rules": [_r(r) for r in rules], "wh": [W, H], "features": X,
                          "probs": probs, "preds": [list(p) for p in preds], "spans": spans})
    return cases


def synth_mark(rng, out_dir):
    from myna_ocr.shrike.apply import mark_markdown
    pages = []
    for f in sorted(glob.glob(os.path.join(out_dir, "*", "pages.json"))):
        for p in json.load(open(f, encoding="utf-8"))["pages"]:
            if p["page_html"]:
                pages.append(p)
    cases = []
    for n in range(400):
        p = rng.choice(pages)
        html = p["page_html"]
        if n % 4 == 1:   # pre-existing marks, links, tables, markdown
            bits = html.split(" ")
            for _ in range(rng.randint(1, 6)):
                k = rng.randrange(len(bits))
                bits[k] = rng.choice(["<u>%s</u>", "~~%s~~", "<s>%s</s>", "<U>%s</u>", "<del>%s</del>",
                                      "<u>www.%s.com</u>", "<ins>http://%s</ins>", "**%s**", "_%s_",
                                      "<table><tr><td>%s</td></tr></table>", "<b>%s</b>"]) % bits[k]
            html = " ".join(bits)
        words = [w["text"] for s in p["page"]["segs"] for _, w in [(None, {"text": t}) for _, t in s["words"]]]
        words = [w for w in words if w.strip()] or ["x"]
        spans = []
        for _ in range(rng.randint(1, 8)):
            i = rng.randrange(len(words))
            j = min(len(words), i + rng.randint(1, 6))
            text = " ".join(words[i:j])
            src = "text"
            if rng.random() < 0.25:   # an OCR reading with a few wrong letters
                src = "image"
                t = list(text)
                for _ in range(rng.randint(0, 2)):
                    if t:
                        t[rng.randrange(len(t))] = rng.choice("abcdeo1l")
                text = "".join(t)
            if rng.random() < 0.1:
                text = rng.choice(["the", "a", "of", "is", "in", "and"])
            spans.append(dict(page=0, kind=rng.choice(["strike", "underline"]), text=text,
                              left=" ".join(words[max(0, i - 6):i]) if rng.random() < 0.8 else "",
                              right=" ".join(words[j:j + 6]) if rng.random() < 0.8 else "", source=src,
                              glue_left=rng.random() < 0.1, glue_right=rng.random() < 0.1))
        as_html = n % 5 != 3
        replace = n % 7 != 6
        out = mark_markdown(html, spans, html=as_html, replace=replace)
        cases.append({"md": html, "spans": spans, "html": as_html, "replace": replace, "out": out})
    return cases


def synth_pdf(rng, n):
    from myna_ocr.document import Page, Seg, Block
    from myna_ocr.export import SearchablePDF
    w = SearchablePDF()
    pages = []
    for _ in range(n):
        W, H = rng.randint(20, 300), rng.randint(20, 300)
        g = np.array([[rng.randint(0, 255) if rng.random() < 0.3 else 255 for _ in range(W)] for _ in range(H)], np.uint8)
        segs = []
        for _ in range(rng.randint(0, 12)):
            words = []
            for _ in range(rng.randint(0, 4)):
                x0, y0 = rng.uniform(-5, W), rng.uniform(-5, H)
                words.append((np.array([x0, y0, x0 + rng.uniform(-30, 80), y0 + rng.uniform(-3, 25)], np.float32),
                              rng.choice(TOKENS + ["\u05e9\u05dc\u05d5\u05dd 12", "ab\u0645\u0631 3.5 \u0645\u0631", "\U0001f600x"])))
            segs.append(Seg(text="", box=np.array([0, 0, 1, 1], np.float32), size=10.0,
                            quarter=rng.choice([0, 0, 1, 2, 3, -1, 5]), words=words))
        page = Page(width=W, height=H, segs=segs, blocks=[], source="ocr", dpi=rng.choice([0.0, 72.0, 300.0, 123.4]))
        gray_given = g if rng.random() < 0.7 else np.ascontiguousarray(g[: max(1, H // 2), : max(1, W // 2)])
        dpi = rng.choice([None, None, 150.0])
        w.add(gray_given, page, dpi)
        pages.append({"page": page_json_(page), "gray": base64.b64encode(gray_given.tobytes()).decode(),
                      "gray_w": int(gray_given.shape[1]), "gray_h": int(gray_given.shape[0]), "dpi": dpi})
    path = os.path.join(os.path.dirname(__file__), "_synth.pdf")
    w.save(path)
    data = open(path, "rb").read()
    os.remove(path)
    return {"pages": pages, "pdf": base64.b64encode(data).decode()}


def synth_overlay(rng, n):
    from myna_ocr.document import Page, Seg, Block
    from myna_ocr.export import overlay
    out = []
    for k in range(n):
        W, H = rng.choice([(rng.randint(30, 400), rng.randint(30, 400)), (rng.randint(1200, 4300), rng.randint(200, 600))])
        g = np.full((H, W), 255, np.uint8)
        g[rng.randrange(H), :] = rng.randrange(256)
        segs, blocks = [], []
        for _ in range(rng.randint(0, 8)):
            x0, y0 = rng.uniform(-40, W + 10), rng.uniform(-40, H + 10)
            segs.append(Seg(text="x", box=np.array([x0, y0, x0 + rng.uniform(-60, 200), y0 + rng.uniform(-10, 60)], np.float32), size=10.0))
        for _ in range(rng.randint(1, 6)):
            x0, y0 = rng.uniform(-40, W + 10), rng.uniform(-40, H + 10)
            lab = rng.choice(LABELS + ["weird_\u00fc", "UPPER Case!", "", "a~{}|"])
            blocks.append(Block(lab, [], np.array([x0, y0, x0 + rng.uniform(-60, 300), y0 + rng.uniform(-10, 120)], np.float32)))
        page = Page(width=W, height=H, segs=segs, blocks=blocks, source="ocr")
        given = g if k % 4 else np.ascontiguousarray(g[: max(1, H * 2 // 3), : max(1, W * 2 // 3)])
        out.append({"page": page_json_(page), "gray": base64.b64encode(given.tobytes()).decode(),
                    "gray_w": int(given.shape[1]), "gray_h": int(given.shape[0]),
                    "overlay": base64.b64encode(overlay(page, given).tobytes()).decode()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "output"))
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    from myna_ocr import render
    rng = random.Random(a.seed)
    render.VOCAB = set(json.load(open(os.path.join(a.out, "vocab.json"), encoding="utf-8")))
    with open(os.path.join(a.out, "synth_render.json"), "w", encoding="utf-8") as f:
        json.dump(synth_render(rng, 600), f, ensure_ascii=False)
    with open(os.path.join(a.out, "synth_shrike.json"), "w", encoding="utf-8") as f:
        json.dump(synth_shrike(rng, a.out, os.path.join(a.models, "shrike.json")), f, ensure_ascii=False)
    with open(os.path.join(a.out, "synth_mark.json"), "w", encoding="utf-8") as f:
        json.dump(synth_mark(rng, a.out), f, ensure_ascii=False)
    with open(os.path.join(a.out, "synth_pdf.json"), "w", encoding="utf-8") as f:
        json.dump([synth_pdf(rng, k) for k in (1, 3, 8)], f, ensure_ascii=False)
    with open(os.path.join(a.out, "synth_overlay.json"), "w", encoding="utf-8") as f:
        json.dump(synth_overlay(rng, 40), f, ensure_ascii=False)
    print("synthetic fixtures written to", a.out)


if __name__ == "__main__":
    main()
