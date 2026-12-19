"""Records the inputs and outputs of the layout area (structure.py, layout.py, tables.py, ordernet.py and pipeline.py's
block / table helpers) while the real pipeline converts the corpus: tests/fixtures/layout/<doc>.json.

Every call of Structure.blocks, Structure.table_html, layout.order_blocks and of each pipeline helper the C# port has
(BlockRules) is recorded with its arguments and its result, segments with every field (float32 values written as the
exact doubles they are), so the C# tests rebuild the exact inputs.  Model outputs are not recorded here: the tests replay
them from tests/fixtures/trace (trace_models.py), whose runs this script makes again in the same order.  Two things the
default pipeline does not do are recorded as well, on the same inputs: TableReader.__call__ on every table_html input
(with tab.onnx's outputs, in <doc>_tab.npz, since those runs are not in the trace), blocks_simple on every
Structure.blocks input, _stack_tables and _sparse_table / _hand_blocks on the inputs of their neighbours.

  python tools/reference/dump_layout.py [docs...] [--models DIR] [--out DIR]
"""
import argparse
import copy
import functools
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))

import myna_ocr.layout as L  # noqa: E402
import myna_ocr.ordernet as ON  # noqa: E402
import myna_ocr.pipeline as PL  # noqa: E402
import myna_ocr.structure as S  # noqa: E402
import myna_ocr.tables as T  # noqa: E402

_st = {"calls": None, "segs": None, "tab": None, "conv": None, "depth": 0}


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


def segs_ref(segs):
    """Key of a snapshot of `segs` (stored once per distinct content)."""
    js = [seg_json(s) for s in segs]
    key = hashlib.sha1(json.dumps(js, ensure_ascii=False).encode()).hexdigest()[:16]
    _st["segs"].setdefault(key, js)
    return key


def block_json(b):
    return {"label": b.label, "segs": [int(i) for i in b.segs], "box": f32(b.box), "html": b.html,
            "lock": bool(getattr(b, "lock", False))}


def blocks_json(bs):
    return [block_json(b) for b in bs]


def rec(d):
    if _st["calls"] is not None:
        _st["calls"].append(d)


def jsonable(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v


# ------------------------------------------------------------------ Structure / TableReader / order
_blocks0 = S.Structure.blocks
_table0 = S.Structure.table_html
_init0 = S.Structure.__init__
_order0 = L.order_blocks


def _init(self, onnx_path, threads=1, tab_ens=None):
    self._dump_name = os.path.basename(onnx_path)
    _init0(self, onnx_path, threads, tab_ens)


def _blocks(self, segs, W, H, rules=None):
    key = segs_ref(segs)
    out = _blocks0(self, segs, W, H, rules)
    simple = L.blocks_simple(copy.deepcopy(segs), W, H)
    rec({"fn": "Structure.blocks", "model": self._dump_name, "segs": key, "W": W, "H": H,
         "rules": None if rules is None else [[f32(r) for r in np.asarray(rules[0], np.float32).reshape(-1, 4)],
                                              [f32(r) for r in np.asarray(rules[1], np.float32).reshape(-1, 4)]],
         "out": blocks_json(out), "wg": [s.wg for s in segs], "simple": blocks_json(simple)})
    return out


def _table(self, segs):
    key = segs_ref(segs)
    out = _table0(self, segs)
    tr = _st["conv"].tables
    tab_out = None
    if tr is not None:
        runs = []
        run0 = tr.sess.run

        def run(names, feeds, *a, **k):
            r = run0(names, feeds, *a, **k)
            runs.append(r)
            return r
        tr.sess.run = run
        try:
            tab_out = tr(segs)
        finally:
            del tr.sess.run
        base = len(_st["tab"]) // 2
        for k, r in enumerate(runs):
            _st["tab"][f"{base + k}.pair"] = r[0]
            _st["tab"][f"{base + k}.node"] = r[1]
        tab_runs = [base + k for k in range(len(runs))]
    rec({"fn": "Structure.table_html", "segs": key, "out": out, "tables": tab_out, "tab_runs": tab_runs if tr else []})
    return out


def _order(blocks, segs, W=0, H=0, net=None, obstacles=None):
    key = segs_ref(segs)
    bj = blocks_json(blocks)
    out = _order0(blocks, segs, W, H, net, obstacles)
    idx = [next(k for k, b in enumerate(blocks) if b is o) for o in out]
    rec({"fn": "order_blocks", "segs": key, "blocks": bj, "W": W, "H": H, "net": net is not None,
         "obstacles": None if obstacles is None else [f32(o) for o in obstacles], "out": idx})
    return out


S.Structure.__init__ = _init
S.Structure.blocks = _blocks
S.Structure.table_html = _table
L.order_blocks = _order


# ------------------------------------------------------------------ pipeline helpers
def _wrap(name, kind):
    f0 = getattr(PL, name)

    @functools.wraps(f0)
    def w(*a, **k):
        args = list(a)
        d = {"fn": name}
        if kind == "html":                          # (html) -> value
            d["html"] = args[0]
            r = f0(*a, **k)
            d["out"] = jsonable(r)
            if name == "_list_table":                # SPARSE_TABLE is off: its rule recorded on the same tables
                d["sparse"] = bool(PL._sparse_table(args[0]))
        elif kind == "ids":                         # (segs, ids) -> value
            d["segs"] = segs_ref(args[0]); d["ids"] = [int(i) for i in args[1]]
            r = f0(*a, **k)
            d["out"] = jsonable(r)
        elif kind == "grid":
            hr, vr, unit = args[:3]
            d["hr"] = [f32(r) for r in np.asarray(hr, np.float32).reshape(-1, 4)]
            d["vr"] = [f32(r) for r in np.asarray(vr, np.float32).reshape(-1, 4)]
            d["unit"] = float(unit); d["extra"] = [jsonable(x) for x in args[3:]]
            r = f0(*a, **k)
            d["out"] = jsonable(r)
        elif kind == "size_median":                 # (sz, segs, ids)
            d["sz"] = f32(args[0]); d["segs"] = segs_ref(args[1]); d["ids"] = [int(i) for i in args[2]]
            r = f0(*a, **k)
            d["out"] = float(r)
        elif kind == "block_text":                  # (segs, bl)
            d["segs"] = segs_ref(args[0]); d["block"] = block_json(args[1])
            r = f0(*a, **k)
            d["out"] = r
        else:                                       # (blocks, [alt,] segs, ...) mutating, maybe returning a list
            blocks = args[0]
            d["blocks"] = blocks_json(blocks)
            if name == "_merge_tables":
                d["alt"] = blocks_json(args[1]); d["segs"] = segs_ref(args[2])
            elif name == "_demote_bullet_tables":
                pass
            else:
                d["segs"] = segs_ref(args[1])
            if name in ("_page_numbers", "_wide_furniture"):
                d["H"] = int(args[2])
            if name == "_edge_furniture":
                d["H"] = int(args[2])
                sz_ok = args[3] if len(args) > 3 else k.get("sz_ok", lambda bl: False)
                d["sz_ok"] = [bool(sz_ok(b)) for b in blocks]
            if name in ("_layer_headings", "_display_furniture"):
                d["sz"] = f32(args[2]); d["body"] = float(args[3])
            if name == "_relabel":
                layer = args[2]
                d["sz"] = None if layer is None else f32(layer.chars.size)
                d["H"] = int(args[3])
            if name == "_glue_table_heads":         # TAB_STACK is off: its rule recorded on the same blocks
                d["stack"] = blocks_json(PL._stack_tables(copy.deepcopy(blocks), args[1]))
            r = f0(*a, **k)
            d["after"] = blocks_json(blocks)
            if isinstance(r, list):
                d["out"] = blocks_json(r)
            if name == "_relabel":                  # HWTEXT is off: its rule recorded on the relabelled blocks
                hb = copy.deepcopy(blocks)
                PL._hand_blocks(hb, args[1])
                d["hand"] = blocks_json(hb)
        rec(d)
        return r
    setattr(PL, name, w)


for _n, _k in [("_list_table", "html"), ("_table_columns", "html"), ("_sparse_table", "html"),
               ("_grid_regions", "grid"), ("_one_line_rows", "ids"), ("_one_line", "ids"),
               ("_size_median", "size_median"), ("_block_text", "block_text"),
               ("_stack_tables", "blocks"), ("_relabel", "blocks"), ("_hand_blocks", "blocks"),
               ("_salutations", "blocks"), ("_page_numbers", "blocks"), ("_wide_furniture", "blocks"),
               ("_edge_furniture", "blocks"), ("_layer_headings", "blocks"), ("_display_furniture", "blocks"),
               ("_list_headings", "blocks"), ("_display_blocks", "blocks"), ("_word_equations", "blocks"),
               ("_scan_headings", "blocks"), ("_glue_table_heads", "blocks"), ("_demote_bullet_tables", "blocks"),
               ("_merge_tables", "blocks")]:
    _wrap(_n, _k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--data", default=os.environ.get("NANO_DOCUMENTS") or os.path.join(DOTNET, "tests", "data"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("NANO_FIXTURES") or os.path.join(DOTNET, "tests", "fixtures"), "layout"))
    a = ap.parse_args()
    docs = a.docs or sorted(os.path.join(a.data, f) for f in os.listdir(a.data))
    os.makedirs(a.out, exist_ok=True)
    conv = PL.Converter(a.models, threads=1)
    _st["conv"] = conv
    for doc in docs:
        name = os.path.splitext(os.path.basename(doc))[0]
        _st.update(calls=[], segs={}, tab={})
        for _index, _page in conv.convert(doc):
            pass
        calls = _st["calls"]
        _st["calls"] = None
        json.dump({"segs": _st["segs"], "calls": calls}, open(os.path.join(a.out, name + ".json"), "w", encoding="utf-8"),
                  ensure_ascii=False)
        if _st["tab"]:
            np.savez_compressed(os.path.join(a.out, name + "_tab.npz"), **_st["tab"])
        by = {}
        for c in calls:
            by[c["fn"]] = by.get(c["fn"], 0) + 1
        print(name, by, flush=True)


if __name__ == "__main__":
    main()
