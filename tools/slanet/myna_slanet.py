"""Myna OCR (Python reference) with SLANet_plus table structure: a prototype hook, outside the normative package.

The hook wraps Converter._blocks (to keep the frame's gray image) and Converter._tables: Myna's own table pass runs as it
is (it still decides whether a block is a table at all); then each block it kept as a table is cropped from the frame,
read by SLANet_plus, and its OCR units (Myna's segments, or segment pieces cut at wide gaps, or words) are put into
SLANet's cells by PaddleX's matcher.  Text is taken from the final segments after the page is assembled, so Myna's later
text fixes still apply.

    merge   none   Myna's table blocks as they are
            stack  Myna's own _stack_tables (MYNA_TAB_STACK) before the table pass
            near   + table blocks whose boxes overlap or touch (gap <= GAP line heights, x overlap >= 30 %) after it
"""
from __future__ import annotations

import html as _html
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slanet as SL  # noqa: E402

from myna_ocr import pipeline as P  # noqa: E402
from myna_ocr.document import Block  # noqa: E402

KEEP = 0.7


def units(segs, ids, mode):
    """OCR units of a table block, [(box, segment index, word indices or None)]: whole segments ("seg"), segment pieces
    cut at whitespace gaps of KEEP x the word height ("piece", Myna's own cell unit) or words ("word")."""
    out = []
    for i in ids:
        s = P._spaced(segs[i])
        ws = [np.asarray(wb, np.float32)[:4] for wb, wt in s.words if str(wt).strip()]
        if mode == "seg" or not ws:
            out.append((np.asarray(s.box, np.float32)[:4], i, None))
            continue
        order = sorted(range(len(ws)), key=lambda k: float(ws[k][0]))
        if mode == "word":
            out += [(ws[k], i, [k]) for k in order]
            continue
        h = max(float(ws[order[0]][3] - ws[order[0]][1]), 1.0)
        pieces, cur = [], [order[0]]
        for p, q in zip(order, order[1:]):
            if ws[q][0] - ws[p][2] >= KEEP * h:
                pieces.append(cur)
                cur = []
            cur.append(q)
        pieces.append(cur)
        for pc in pieces:
            bx = np.array([min(ws[k][0] for k in pc), min(ws[k][1] for k in pc), max(ws[k][2] for k in pc), max(ws[k][3] for k in pc)], np.float32)
            out.append((bx, i, pc))
    return out


def unit_text(segs, u):
    """A unit's text: the segment's text, or its words joined by spaces (no space between two Han / kana words)."""
    _, i, ks = u
    s = P._spaced(segs[i])
    if ks is None:
        return s.text
    ws = [str(wt) for wb, wt in s.words if str(wt).strip()]
    out = ""
    for k in ks:
        w = ws[k]
        if out and not (P._HAN_RE.search(out[-1]) and P._HAN_RE.search(w[0])):
            out += " "
        out += w
    return out


def merge_near(blocks, segs, gap=1.5):
    tabs = sorted([b for b in blocks if b.label == "table"], key=lambda b: float(b.box[1]))
    if len(tabs) < 2:
        return blocks
    hs = [float(segs[i].box[3] - segs[i].box[1]) for b in tabs for i in b.segs]
    lh = float(np.median(hs)) if hs else 10.0
    others = [b for b in blocks if b.label != "table"]
    changed = True
    while changed:
        changed = False
        for a in range(len(tabs)):
            for b in range(a + 1, len(tabs)):
                A, B = tabs[a].box, tabs[b].box
                ox = min(A[2], B[2]) - max(A[0], B[0])
                oy = min(A[3], B[3]) - max(A[1], B[1])
                if ox >= 0.3 * min(A[2] - A[0], B[2] - B[0]) and oy >= -gap * lh:
                    tabs[a] = Block("table", list(tabs[a].segs) + list(tabs[b].segs),
                                    np.array([min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])], np.float32))
                    del tabs[b]
                    changed = True
                    break
            if changed:
                break
    if len(tabs) == len([b for b in blocks if b.label == "table"]):
        return blocks
    return others + tabs


def merge_grid(blocks, segs, gap=1.5, accept=None):
    """Table blocks whose boxes are within `gap` line heights of each other in both axes (overlapping, stacked or side by
    side) are one table, repeated on the merged boxes until nothing changes; a merged table takes every segment whose
    centre lies inside its box (cells the layout gave to text blocks between the fragments)."""
    tabs = [b for b in blocks if b.label == "table"]
    if len(tabs) < 2:
        return blocks
    lh = float(np.median([float(s.box[3] - s.box[1]) for s in segs])) if segs else 10.0
    groups = [([t], [float(v) for v in t.box[:4]]) for t in tabs]
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                A, B = groups[i][1], groups[j][1]
                dx = max(A[0] - B[2], B[0] - A[2], 0.0)
                dy = max(A[1] - B[3], B[1] - A[3], 0.0)
                if dx <= gap * lh and dy <= gap * lh:
                    groups[i] = (groups[i][0] + groups[j][0], [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])])
                    del groups[j]
                    changed = True
                    break
            if changed:
                break
    if len(groups) == len(tabs):
        return blocks
    sb = np.array([s.box[:4] for s in segs], np.float32).reshape(-1, 4)
    cx, cy = (sb[:, 0] + sb[:, 2]) / 2, (sb[:, 1] + sb[:, 3]) / 2
    new = []
    for g, (x0, y0, x1, y1) in groups:
        if len(g) == 1:
            new.append(g[0]); continue
        ins = {i for i in range(len(segs)) if x0 <= cx[i] <= x1 and y0 <= cy[i] <= y1} | {i for b in g for i in b.segs}
        if accept is not None and not accept(sorted(ins)):   # guard rejected the merge: the fragments stay as they were
            new.extend(g); continue
        own = sum(len(b.segs) for b in g)
        if os.environ.get("SL_DEBUG"):
            print(f"merge_grid: {len(g)} tables, {own} segs, +{len(ins) - own} absorbed, box {[round(v) for v in (x0, y0, x1, y1)]}", file=sys.stderr)
        new.append(Block("table", sorted(ins), np.array([x0, y0, x1, y1], np.float32)))
    taken = {i for b in new for i in b.segs}
    rest = []
    for b in blocks:
        if b.label == "table":
            continue
        keep = [i for i in b.segs if i not in taken]
        if len(keep) == len(b.segs):
            rest.append(b)
        elif keep:
            bx = sb[keep]
            rest.append(Block(b.label, keep, np.array([bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()], np.float32), b.html))
    return rest + new


class Hook:
    def __init__(self, conv, merge="none", pad=0.5, threads=1, backend="ort", guard=0):
        self.conv, self.merge, self.pad, self.guard = conv, merge, pad, guard
        self.net = SL.SLANet(backend, threads)
        self.stash = {}           # sorted seg ids -> (tokens, cell boxes in page px, score, ms)
        self.ms = []
        C = type(conv)
        ob, ot = C._blocks, C._tables
        hook = self

        def _blocks(self_, gray, segs, t, layer=None):
            hook.gray = gray
            return ob(self_, gray, segs, t, layer)

        def _tables(self_, blocks, segs):
            if hook.merge in ("stack", "near"):
                blocks[:] = P._stack_tables(blocks, segs)
            if hook.merge == "near":
                blocks[:] = merge_near(blocks, segs)
            if hook.merge == "grid":
                acc = None
                if hook.guard:
                    read = self_.structure.table_html if self_.structure is not None else self_.tables
                    def acc(ids):   # guard: a merged table must read (Myna's own table pass) as >= GUARD_COLS columns
                        h = read([P._spaced(segs[i]) for i in ids])
                        return bool(h) and P._table_columns(h) >= hook.guard
                blocks[:] = merge_grid(blocks, segs, float(os.environ.get("SL_GAP", "1.5")), acc)
            ot(self_, blocks, segs)
            for bl in blocks:
                if bl.label == "table" and bl.html:
                    hook.read(bl, segs)

        C._blocks, C._tables = _blocks, _tables

    def read(self, bl, segs):
        g = self.gray
        H, W = g.shape[:2]
        lh = float(np.median([segs[i].box[3] - segs[i].box[1] for i in bl.segs])) if bl.segs else 10.0
        p = self.pad * lh
        x0, y0 = max(0, int(bl.box[0] - p)), max(0, int(bl.box[1] - p))
        x1, y1 = min(W, int(np.ceil(bl.box[2] + p))), min(H, int(np.ceil(bl.box[3] + p)))
        crop = np.ascontiguousarray(g[y0:y1, x0:x1])
        t = time.perf_counter()
        toks, boxes, sc = self.net(crop)
        ms = 1000 * (time.perf_counter() - t)
        self.ms.append((ms, crop.shape, len(toks)))
        boxes = boxes + np.array([x0, y0, x0, y0], np.float32)
        self.stash[tuple(sorted(bl.segs))] = (toks, boxes, sc, ms)


def table_shape(h):
    """(rows, columns, share of empty cells) of a table's HTML."""
    import re
    rows = re.findall(r"<tr>(.*?)</tr>", h, re.S)
    cells = [re.findall(r"<t[dh]([^>]*)>(.*?)</t[dh]>", r, re.S) for r in rows]
    ncol = max([sum(int((re.findall(r'colspan="(\d+)"', at) or [1])[0]) for at, _ in r) for r in cells] or [0])
    allc = [c for r in cells for c in r]
    return len(rows), ncol, sum(1 for _, t in allc if not re.sub(r"<[^>]+>", "", t).strip()) / max(1, len(allc))


def use_slanet(myna_html, sl_html):
    """Gate: SLANet's table replaces Myna's unless it leaves clearly more cells empty (> +0.10: its cells do not match the
    text, e.g. handwriting) or it has fewer columns than a Myna table that looks complete (< 15 % empty cells)."""
    _, c1, e1 = table_shape(myna_html)
    _, c2, e2 = table_shape(sl_html)
    if e2 > e1 + 0.10:
        return False
    if c2 < c1 and e1 < 0.15:
        return False
    return True


def render(page, stash, unit_mode, drop_empty=True, matcher="paddlex", gate=False):
    """page.html with every SLANet-read table replaced; returns (html, n replaced).  The page's k-th <table> is its k-th
    table block with HTML (later passes may have edited the HTML text, so it is located by position)."""
    import re
    tbl = [bl for bl in page.blocks if bl.label == "table" and bl.html]
    spans = [m.span() for m in re.finditer(r"<table.*?</table>", page.html, flags=re.S)]
    if len(spans) != len(tbl):
        return page.html, -1
    out, last, n = [], 0, 0
    for bl, (s0, s1) in zip(tbl, spans):
        st = stash.get(tuple(sorted(bl.segs)))
        if st is None or not len(st[1]):
            continue
        toks, boxes, sc, _ = st
        us = units(page.segs, bl.segs, unit_mode)
        cbx, obx = [list(map(float, b)) for b in boxes], [list(map(float, u[0])) for u in us]
        m = SL.match_aligned(toks, cbx, obx) if matcher == "aligned" else SL.match(cbx, obx)
        for k in m:   # within a cell: units top to bottom by line (y overlap), then left to right
            m[k] = SL.reading_order([us[j][0] for j in m[k]], m[k])
        h = SL.html(toks, m, [unit_text(page.segs, u) for u in us])
        h = SL.drop_empty_rows(h) if drop_empty else h
        if gate and not use_slanet(bl.html, h):
            continue
        if gate == "trunc" and len(toks) >= SL.MAX_TOKENS:   # decoder hit its length limit: the structure is cut off
            continue
        out.append(page.html[last:s0])
        out.append(h)
        last = s1
        n += 1
    out.append(page.html[last:])
    return "".join(out), n
