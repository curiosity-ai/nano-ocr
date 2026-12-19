"""Synthetic stress fixtures for the layout area: tests/fixtures/layout/synth/<case>/ (calls.json, index.json, NNNNN_<model>.npz).

The corpus pages are small (tables of 12-36 words, no picture obstacles, no page past WordGraph's 2048-word band), so
this script builds larger synthetic pages (two columns of text, a 500+ word ruled table, running heads, a right-to-left
page, picture boxes) and runs the real Python code on them with stand-in models: deterministic functions of the model
inputs (fixed random projections of the features), recorded exactly as trace_models.py records onnxruntime, so the C#
tests replay the same outputs and check the same feeds.  It also records the pure helpers on random inputs:
tabnet._clusters / decode / html, ordernet.refine / decode, wordgraph.graph_clusters_py, xy_cut, segs_in_order.

  python tools/reference/dump_layout_synth.py [--out DIR]
"""
import argparse
import json
import os

import numpy as np

import myna_ocr.layout as L
import myna_ocr.ordernet as ON
import myna_ocr.structure as S
import myna_ocr.tabnet as TN
import myna_ocr.tables as T
import myna_ocr.wordgraph as WG
from myna_ocr.document import Block, Seg, union

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def f32(v):
    return [float(x) for x in np.asarray(v, np.float32).reshape(-1)]


def words_json(ws):
    return [[f32(wb), str(wt)] for wb, wt in ws]


def seg_json(s):
    return {"text": s.text, "box": f32(s.box), "size": float(s.size), "bold": float(s.bold), "quarter": int(s.quarter),
            "words": words_json(s.words), "source": s.source, "conf": float(s.conf), "line": int(s.line),
            "chars": [[int(c) for c in wc] for wc in s.chars], "wloose": [f32(w) for w in s.wloose],
            "wspaced": None if s.wspaced is None else words_json(s.wspaced), "hw": bool(s.hw),
            "alt": None if s.alt is None else [s.alt[0], words_json(s.alt[1])], "alt_conf": float(s.alt_conf), "wg": s.wg}


def block_json(b):
    return {"label": b.label, "segs": [int(i) for i in b.segs], "box": f32(b.box), "html": b.html,
            "lock": bool(getattr(b, "lock", False))}


class Recorder:
    """Stand-in model: outputs are fixed random projections of the inputs; every run is recorded like trace_models."""

    def __init__(self, d, state, model, fn, extra=None):
        self.d, self.state, self.model, self.fn, self.extra = d, state, model, fn, extra or {}

    def run(self, names, feeds, *a, **k):
        out = self.fn(feeds)
        seq = self.state["seq"]; self.state["seq"] += 1
        arrays = {f"in.{k}": np.asarray(v) for k, v in {**feeds, **self.extra}.items()}
        arrays.update({f"out.{n}": np.asarray(v) for n, v in out.items()})
        fn = f"{seq:05d}_{self.model[:-5]}.npz"
        np.savez_compressed(os.path.join(self.d, fn), **arrays)
        self.state["index"].append({"seq": seq, "file": fn, "model": self.model})
        return list(out.values())


def wg_fn(seed):
    r = np.random.default_rng(seed)
    A = r.normal(0, 0.3, (WG.N_FEAT, len(WG.CLASSES))).astype(np.float32)
    Bt = r.normal(0, 0.8, (WG.N_FEAT, 4)).astype(np.float32)
    E = r.normal(0, 0.3, (WG.N_EDGE, 4)).astype(np.float32)

    def fn(feeds):
        f, ef = feeds["feats"], feeds["ef"]
        cls = f @ A
        cls[..., 10] += 2.0                                             # Text
        cls[..., 6] += 5.0 * f[..., 16]                                 # Page-header near the top
        cls[..., 5] += 5.0 * f[..., 17]                                 # Page-footer near the bottom
        cls[..., 9] += 4.0 * (f[..., 44] + f[..., 45] + f[..., 46])     # Table: ruling lines around the word
        cls[..., 8] += 3.0 * (f[..., 8] > 0.3)                          # Section-header: large type
        edge = ef @ E                                                   # block, cell, row, col
        edge[..., 0] += 3.0 * ef[..., 9] + 2.0 * ef[..., 2] + 1.0 * (ef[..., 5] < 0.8) - 2.0
        edge[..., 1] += 5.0 * ef[..., 9] - 2.5
        edge[..., 2] += 4.0 * ef[..., 8] - 2.0
        edge[..., 3] += 3.0 * ef[..., 2] - 1.0
        return {"cls": cls.astype(np.float32), "tab": (f @ Bt).astype(np.float32), "edge": edge.astype(np.float32)}
    return fn


def tab_fn(seed):
    r = np.random.default_rng(seed)
    Pw = r.normal(0, 0.3, (TN.N_PAIR, 3)).astype(np.float32)
    Nw = r.normal(0, 1.0, (TN.N_FEAT, 4)).astype(np.float32)

    def fn(feeds):
        pf = feeds["pairf"][0]
        pl = (pf @ Pw).transpose(2, 0, 1)
        pl[0] += 3.0 * pf[..., 8] - 3.0 * pf[..., 9] - 1.0             # same cell: same line, no wide gap
        pl[1] += 4.0 * pf[..., 8] - 2.0                                 # same row
        pl[2] += 3.0 * pf[..., 2] - 1.0                                 # same column: x overlap
        pl = 0.5 * (pl + pl.transpose(0, 2, 1))
        return {"pair": pl[None].astype(np.float32), "node": (feeds["feats"] @ Nw - 1.0).astype(np.float32)}
    return fn


def order_fn(seed):
    r = np.random.default_rng(seed)
    w = r.normal(0, 1.0, ON.NP).astype(np.float32)

    def fn(feeds):
        A = feeds["P"][0] @ w
        return {"S": (A - A.T)[None].astype(np.float32)}
    return fn


ARABIC = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
LATIN = "abcdefghijklmnopqrstuvwxyz"


def make_word(r, rtl, numeric=False):
    if numeric:
        return r.choice(["12.5", "3,400", "(7)", "-", "n/a", "45%", "2019", "$12"])
    k = int(r.integers(1, 9))
    if rtl:
        return "".join(r.choice(list(ARABIC), k))
    w = "".join(r.choice(list(LATIN), k))
    x = r.random()
    return w.capitalize() if x < 0.2 else (w + "." if x < 0.3 else (w + "-" if x < 0.33 else w))


def page(seed, rtl=False, cols=2, lines_per_col=60, table=(24, 6), W=1700, H=2200, ocr=False):
    """Segments of a synthetic page: running head, columns of text lines (segments of a few words), a ruled table."""
    r = np.random.default_rng(seed)
    segs, line = [], 0

    def add(ws, size, bold=0.0, wide=False):
        nonlocal line
        boxes = [b for b, _ in ws]
        s = Seg(text=" ".join(t for _, t in ws), box=union(boxes), size=float(size), bold=bold,
                words=[(np.asarray(b, np.float32), t) for b, t in ws], source="ocr" if ocr else "text", line=line,
                wloose=[np.asarray([b[0], b[1] - 0.2 * size, b[2], b[3] + 0.1 * size], np.float32) for b, _ in ws] if not ocr else [])
        segs.append(s)

    def text_line(x0, x1, y, size, n_words=None, numeric=False, gap=None):
        ws, x = [], x0
        while x < x1:
            t = make_word(r, rtl, numeric)
            w = (len(t) * 0.5 + r.random() * 0.2) * size
            if x + w > x1:
                break
            ws.append(([x, y, x + w, y + size * (0.7 + 0.1 * r.random())], t))
            x += w + (gap or size * (0.25 + 0.1 * r.random()))
            if n_words and len(ws) >= n_words:
                break
        return ws

    # running head and page number
    add(text_line(100, 900, 40, 16, 6), 16.0)
    line += 1
    add([([W / 2 - 10, H - 60, W / 2 + 14, H - 44], "17")], 16.0)
    line += 1
    # title
    add(text_line(200, 1400, 120, 34, 5), 34.0, bold=1.0)
    line += 1
    colw = (W - 200 - 60 * (cols - 1)) / cols
    y0 = 220
    for c in range(cols):
        x0 = 100 + c * (colw + 60)
        y = y0
        for k in range(lines_per_col):
            size = 18.0 + float(r.random() * 0.4)
            ws = text_line(x0, x0 + colw, y, size)
            # split some lines into two segments at a wide gap (the segment structure WordGraph reads)
            if len(ws) > 4 and r.random() < 0.2:
                cut = len(ws) // 2
                add(ws[:cut], size)
                add(ws[cut:], size)
            elif ws:
                add(ws, size)
            line += 1
            y += size * (1.35 if r.random() > 0.08 else 2.6)
    tab_segs = []
    if table:
        nr, nc = table
        ty = y0 + lines_per_col * 18 * 1.45 + 60
        cw = (W - 200) / nc
        for i in range(nr):
            yy = ty + i * 30
            for j in range(nc):
                # jittered: an exact grid makes equal neighbour distances, and which of two equally near words numpy's
                # argpartition keeps depends on its SIMD dispatch (see WordGraph.Neighbours)
                ws = text_line(100 + j * cw + 8 + float(r.random()) * 0.05, 100 + (j + 1) * cw - 8, yy + float(r.random()) * 0.05, 16.0, n_words=int(r.integers(1, 4)),
                               numeric=(j > 0 and i > 0))
                if ws:
                    tab_segs.append(len(segs))
                    add(ws, 16.0)
            line += 1
        hr = [[100, ty - 6 + i * 30, W - 100, ty - 5 + i * 30] for i in range(nr + 1)]
        vr = [[100 + j * cw, ty - 6, 101 + j * cw, ty - 5 + nr * 30] for j in range(nc + 1)]
    else:
        hr, vr = [], []
    H = max(H, int(max(float(sg.box[3]) for sg in segs) + 120))
    segs[1].box[1::2] += H - 2200                      # the page number at the foot of the page as it now is
    for wb, _ in segs[1].words:
        wb[1::2] += H - 2200
    return segs, tab_segs, (np.asarray(hr, np.float32).reshape(-1, 4), np.asarray(vr, np.float32).reshape(-1, 4)), W, H


def run_case(out, name, seed, **kw):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    state = {"seq": 0, "index": []}
    segs, tab_segs, rules, W, H = page(seed, **kw)
    st = object.__new__(S.Structure)
    st.threads, st.nf, st.ne, st.uses_rules = 1, WG.N_FEAT, WG.N_EDGE, True
    st.sess = Recorder(d, state, "wordgraph_mt.onnx", wg_fn(seed), extra={"task": np.array([0], np.int64)})
    st._tab_path = "wordgraph_tab.onnx"
    st._tab = (Recorder(d, state, "wordgraph_tab.onnx", wg_fn(seed + 1)), WG.N_FEAT, WG.N_EDGE)
    tr = object.__new__(T.TableReader)
    tr.sess = Recorder(d, state, "tab.onnx", tab_fn(seed + 2))
    st.tab_ens = tr
    net = object.__new__(ON.OrderNet)
    net.sess, net.tau = Recorder(d, state, "order.onnx", order_fn(seed + 3)), 0.0
    calls = []
    sj = [seg_json(s) for s in segs]
    blocks = st.blocks(segs, W, H, rules)
    calls.append({"fn": "Structure.blocks", "model": "wordgraph.onnx", "segs": sj, "W": W, "H": H,
                  "rules": [[f32(x) for x in rules[0]], [f32(x) for x in rules[1]]], "out": [block_json(b) for b in blocks],
                  "wg": [s.wg for s in segs], "simple": [block_json(b) for b in L.blocks_simple(segs, W, H)]})
    for ids in [tab_segs, [i for b in blocks if b.label == "table" for i in b.segs]]:
        if not ids:
            continue
        ts = [segs[i] for i in ids]
        h = st.table_html(ts)
        h2 = tr(ts)
        calls.append({"fn": "Structure.table_html", "segs_idx": ids, "out": h, "tables": h2})
    # obstacles: a picture box in the text flow and a page-sized background (ignored)
    obst = [np.array([300, 600, 900, 1000], np.float32), np.array([0, 0, W, H], np.float32)]
    for o in (None, obst):
        out_b = L.order_blocks(blocks, segs, W, H, net, o)
        calls.append({"fn": "order_blocks", "blocks": [block_json(b) for b in blocks], "W": W, "H": H, "net": True,
                      "obstacles": None if o is None else [f32(x) for x in o], "out": [next(k for k, b in enumerate(blocks) if b is x) for x in out_b]})
    out_b = L.order_blocks(blocks, segs, W, H, None, None)
    calls.append({"fn": "order_blocks", "blocks": [block_json(b) for b in blocks], "W": W, "H": H, "net": False, "obstacles": None,
                  "out": [next(k for k, b in enumerate(blocks) if b is x) for x in out_b]})
    json.dump(state["index"], open(os.path.join(d, "index.json"), "w"))
    json.dump({"segs": sj, "calls": calls}, open(os.path.join(d, "calls.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(name, len(segs), "segments", sum(len(s.words) for s in segs), "words", state["seq"], "model runs", len(blocks), "blocks")


def pure(out):
    r = np.random.default_rng(7)
    cases = []
    for k in range(40):
        n = int(r.integers(2, 40))
        p = r.random((n, n)).astype(np.float32)
        p = 0.5 * (p + p.T)
        if k % 3 == 0:   # ties
            p = np.round(p * 4) / 4
        cases.append({"fn": "tn_clusters", "p": f32(p), "n": n, "out": TN._clusters(p, 0.5)})
    for k in range(30):
        n = int(r.integers(2, 30))
        A = r.normal(0, 2, (n, n)).astype(np.float32)
        Sm = (A - A.T).astype(np.float32)
        start = [int(x) for x in r.permutation(n)]
        rank = np.empty(n, np.int64); rank[start] = np.arange(n)
        cases.append({"fn": "refine", "S": f32(Sm), "n": n, "start": start, "out": [int(x) for x in ON.refine(Sm, start, 0.0)],
                      "decode": [int(x) for x in ON.decode(Sm, rank)]})
    for k in range(30):
        n = int(r.integers(1, 60))
        m = int(r.integers(0, 4 * n))
        pairs = {}
        for _ in range(m):
            a, b = int(r.integers(0, n)), int(r.integers(0, n))
            if a == b:
                continue
            a, b = min(a, b), max(a, b)
            pairs[(a, b)] = (float(r.random() * 3), int(r.integers(1, 4))) if k % 2 else float(r.random())
        members = [[i * 2, i * 2 + 1] for i in range(n)] if k % 4 == 1 else None
        cases.append({"fn": "graph_clusters", "n": n, "pairs": [[a, b, *(v if isinstance(v, tuple) else (v, 1))] for (a, b), v in pairs.items()],
                      "members": members, "out": WG.graph_clusters_py(n, pairs, 0.5, members)})
    for k in range(40):
        n = int(r.integers(1, 40))
        xy = (r.random((n, 2)) * 1000).astype(np.float32)
        wh = (r.random((n, 2)) * np.array([300, 60]) + 5).astype(np.float32)
        if k % 5 == 0:
            xy = np.round(xy / 50) * 50
        boxes = np.concatenate([xy, xy + wh], 1).astype(np.float32)
        unit = float(r.random() * 30 + 5)
        rtl = bool(k % 3 == 0)
        splits = []
        order = L.xy_cut(boxes, unit, rtl, splits)
        cases.append({"fn": "xy_cut", "boxes": [f32(b) for b in boxes], "unit": unit, "rtl": rtl, "out": [int(i) for i in order],
                      "splits": [[[int(i) for i in a], [int(i) for i in b], int(ax), float(w)] for a, b, ax, w in splits]})
    for k in range(20):
        n = int(r.integers(3, 30))
        words = []
        for i in range(n):
            x, y = float(r.random() * 800), float(np.floor(r.random() * 10) * 25 + r.random() * 3)
            t = make_word(r, k % 4 == 0, numeric=bool(r.random() < 0.3))
            words.append([x, y, x + 20 + float(r.random() * 80), y + 14 + float(r.random() * 4), t])
        f, ids, u = TN.features(words)
        pf = TN.pair_features(u)
        pair = (r.random((3, n, n)) * 0.6 + 0.2).astype(np.float32)
        pair = 0.5 * (pair + pair.transpose(0, 2, 1))
        node = r.random((n, 4)).astype(np.float32)
        st = TN.decode(words, pair, node)
        cases.append({"fn": "tabnet", "words": words, "feats": f32(f), "ids": [int(i) for i in ids], "pairf": f32(pf),
                      "pair": f32(pair), "node": f32(node), "decode": [[c[0], c[1], c[2], c[3], [int(i) for i in c[4]], c[5], c[6]] for c in st["cells"]],
                      "nrow": st["nrow"], "ncol": st["ncol"], "html": TN.html(words, st)})
    for k in range(20):
        n = int(r.integers(1, 80))
        x = (r.random(n) * 900).astype(np.float32)
        y = (np.floor(r.random(n) * 12) * 22 + r.random(n) * 6).astype(np.float32)
        boxes = np.stack([x, y, x + 10 + (r.random(n) * 60).astype(np.float32), y + 14 + (r.random(n) * 6).astype(np.float32)], 1).astype(np.float32)
        line, seg, pos, nseg = WG.segment_words(boxes)
        cases.append({"fn": "segment_words", "boxes": [f32(b) for b in boxes],
                      "out": [[int(v) for v in a] for a in (line, seg, pos, nseg)]})
    os.makedirs(out, exist_ok=True)
    json.dump(cases, open(os.path.join(out, "pure.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("pure", len(cases), "cases")


SPECIAL = ["Page 12", "- 3 -", "iv", "17", "www.example.com", "doi: 10.1000/xyz", "Vol. 3 No. 2", "\u00a9 2020 Elsevier",
           "Dear Sir or Madam:", "Best regards,", "Introduction", "results show that the", "Table 1. Results", "$$x^2+y^2=z^2$$",
           "(1)", "(2.3)", "1.", "\u2022 item one", "Energy efficiency", "the quick brown fox jumps over the lazy dog.",
           "Journal of Physics 2019", "Downloaded from example.org", "a = b + c", "Chapter Two", "Sincerely,", "3.2 Methods",
           "lowercase heading", "Heading, with comma", "E = mc^2", "Theorem", "Note", "Chromosome 5", "Revenue", "2019 2020",
           "March 3, 2021", "Please cite this article", "Kind regards", "Seite 4", "\u0441\u0442\u0440. 5", "x"]


def html_table(rows):
    return "<table>\n" + "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "\n</table>"


HTMLS = [html_table([["\u2022", "First item of a list with prose text here"], ["\u2022", "Second item with even more prose text"]]),
         html_table([["1.", "Install the package and read the docs"], ["2.", "Run the command line tool on a file"], ["", "continuation"]]),
         html_table([["Name", "2019", "2020"], ["Revenue", "12", "14"], ["Cost", "3", "4"]]),
         html_table([["only one column of text"], [""], ["another"]]),
         "<table>\n<tr><th colspan=\"3\">Head</th></tr>\n<tr><td>a</td><td>b</td><td>c</td></tr>\n</table>",
         html_table([["I", "Bullet like text in the second column, quite long indeed"], ["o", "More prose that runs on and on"]]),
         html_table([["a &amp; b", "x &lt; y"], ["", "z"]])]


def rule_pages(out):
    """BlockRules on random pages of special texts (the corpus rarely triggers the label fixes): recorded through
    dump_layout's wrappers into layout/synth/rules.json, the corpus fixtures' format."""
    import copy
    import dump_layout as DL
    import myna_ocr.pipeline as PL
    r = np.random.default_rng(21)
    DL._st.update(calls=[], segs={}, tab={})
    labels = ["text", "heading", "page_furniture", "list", "caption", "footnote", "equation", "table", "figure"]
    for k in range(60):
        H, W = 2200, 1700
        n = int(r.integers(4, 30))
        segs, nchar, sizes = [], 0, []
        y = 20.0
        for i in range(n):
            t = str(r.choice(SPECIAL))
            size = float(r.choice([10.0, 10.0, 12.0, 18.0, 24.0])) + float(r.random() * 0.01)
            x0 = float(r.random() * 800)
            h = size * (1.0 + 0.2 * r.random())
            y = y + float(r.random() * 140) if i < n - 2 else float(H - 60 - r.random() * 100)
            if i == 0:
                y = float(r.random() * 120)
            box = np.array([x0, y, x0 + 9 * len(t), y + h], np.float32)
            ws, x = [], x0
            for w in t.split():
                ws.append((np.array([x, y, x + 9 * len(w), y + h], np.float32), w)); x += 9 * len(w) + 9
            ocr = k % 2 == 1
            chars = [] if ocr else [[nchar + j for j in range(len(w))] for _, w in ws]
            nchar += sum(len(w) for _, w in ws)
            sizes += [size] * sum(len(w) for _, w in ws)
            line = i if r.random() > 0.2 or i == 0 else segs[-1].line
            segs.append(Seg(text=t, box=box, size=h if ocr else size, words=ws, source="ocr" if ocr else "text", line=line,
                            chars=chars, hw=bool(r.random() < 0.4)))
        blocks, i = [], 0
        while i < n:
            m = int(r.integers(1, 4))
            ids = list(range(i, min(n, i + m)))
            b = Block(str(r.choice(labels)), ids, union([segs[j].box for j in ids]))
            if b.label == "table":
                b.html = str(r.choice(HTMLS))
            if r.random() < 0.1:
                b.lock = True
            blocks.append(b)
            i += m
        layer = None
        if k % 2 == 0:
            class _C: pass
            layer = _C(); layer.chars = _C(); layer.chars.size = np.asarray(sizes, np.float32)
        PL._relabel(copy.deepcopy(blocks), segs, layer, H)
        PL._glue_table_heads(copy.deepcopy(blocks), segs)
        PL._demote_bullet_tables(copy.deepcopy(blocks))
        PL._display_blocks(copy.deepcopy(blocks), segs)
        alt = copy.deepcopy(blocks)
        for b in alt:
            if r.random() < 0.3:
                b.label = "table"
        PL._merge_tables(copy.deepcopy(blocks), alt, segs)
        PL._one_line_rows(segs, list(range(min(n, 6))))
        PL._one_line(segs, list(range(min(n, 3))))
        for h in HTMLS:
            PL._list_table(h); PL._table_columns(h)
        hr = [[float(r.random() * 200), y0, float(1200 + r.random() * 300), y0 + 1] for y0 in np.sort(r.random(int(r.integers(0, 8))) * 800 + 300)]
        vr = [[x0, float(250 + r.random() * 80), x0 + 1, float(1100 + r.random() * 100)] for x0 in np.sort(r.random(int(r.integers(0, 8))) * 1200 + 100)]
        PL._grid_regions(hr, vr, float(10 + r.random() * 10))
    calls = DL._st["calls"]
    json.dump({"segs": DL._st["segs"], "calls": calls}, open(os.path.join(out, "rules.json"), "w", encoding="utf-8"), ensure_ascii=False)
    DL._st["calls"] = None
    print("rules", len(calls), "calls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.environ.get("MYNA_FIXTURES") or os.path.join(DOTNET, "tests", "fixtures"), "layout", "synth"))
    a = ap.parse_args()
    run_case(a.out, "big", 11, cols=2, lines_per_col=70, table=(80, 6))
    run_case(a.out, "rtl", 12, rtl=True, cols=2, lines_per_col=20, table=(12, 4))
    run_case(a.out, "ocr", 13, cols=3, lines_per_col=25, table=(10, 5), ocr=True)
    run_case(a.out, "small", 14, cols=1, lines_per_col=8, table=None)
    pure(a.out)
    rule_pages(a.out)


if __name__ == "__main__":
    main()
