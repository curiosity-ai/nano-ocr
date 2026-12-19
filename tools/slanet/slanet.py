"""SLANet_plus table structure recognition, reproduced from PaddleX 3.x (Apache-2.0):

  preprocessing   paddlex/inference/models/table_structure_recognition/predictor.py (TablePredictor.process):
                  ResizeByLong(488, cv2 INTER_LINEAR, round()), Normalize(1/255, ImageNet mean/std on the BGR
                  channels in order), Pad to 488x488 bottom/right with 0, CHW
  postprocessing  .../table_structure_recognition/processors.py TableLabelDecode (merge_no_span_structure:
                  '<td>' removed, '<td></td>' appended; 'sos' + dict + 'eos'; boxes x (488 / ratio))
  matching        paddlex/inference/pipelines/table_recognition/table_recognition_post_processing.py
                  (match_table_and_ocr: each OCR box goes to the cell with max IoU, then min L1 distance;
                  get_html_result)

Backends: onnxruntime over the paddle2onnx export (default), or Paddle Inference over the original model.
"""
from __future__ import annotations

import html as _html
import json
import os

import cv2
import numpy as np

MODEL_DIR = os.environ.get("SLANET_DIR", "/home/user/paddle_models/SLANet_plus")
MAX_LEN = 488
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _dict():
    c = json.load(open(os.path.join(MODEL_DIR, "config.json")))["PostProcess"]["character_dict"]
    c = list(c)
    if "<td></td>" not in c:
        c.append("<td></td>")
    if "<td>" in c:
        c.remove("<td>")
    return ["sos"] + c + ["eos"]


CHARS = _dict()
END = len(CHARS) - 1
TD = ("<td>", "<td", "<td></td>")
MAX_TOKENS = 499   # the export decodes at most 501 steps (max_text_length 500 + start); a structure this long was cut off


def preprocess(img: np.ndarray):
    """img: HxW gray or HxWx3 BGR uint8 -> (x [1,3,488,488] float32, ori (w, h))."""
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    h, w = img.shape[:2]
    s = MAX_LEN / max(h, w)
    rh, rw = round(h * s), round(w * s)
    if (rw, rh) != (w, h):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x = (img.astype(np.float32) * np.float32(1 / 255) - MEAN) / STD
    pad = np.zeros((MAX_LEN, MAX_LEN, 3), np.float32)
    pad[:rh, :rw] = x
    return np.ascontiguousarray(pad.transpose(2, 0, 1)[None]), (w, h)


def decode(loc: np.ndarray, probs: np.ndarray, ori):
    """loc [1,T,8], probs [1,T,C] -> (tokens, boxes [n,4] x0y0x1y1 in crop px, score)."""
    idx = probs[0].argmax(-1)
    pm = probs[0].max(-1)
    ow, oh = ori
    ratio = min(MAX_LEN / ow, MAX_LEN / oh)
    sw, sh = MAX_LEN / ratio, MAX_LEN / ratio
    toks, boxes, sc = [], [], []
    for t, c in enumerate(idx):
        c = int(c)
        if t > 0 and c == END:
            break
        if c in (0, END):
            continue
        tok = CHARS[c]
        if tok in TD:
            b = loc[0, t] * np.array([sh, sw] * 4, np.float32)   # PaddleX: scales[0::2] = h_scale (equal here)
            b = b.astype(int)
            boxes.append([b[0::2].min(), b[1::2].min(), b[0::2].max(), b[1::2].max()])
        toks.append(tok)
        sc.append(pm[t])
    return toks, np.array(boxes, np.float32).reshape(-1, 4), float(np.mean(sc)) if sc else 0.0


class SLANet:
    def __init__(self, backend="ort", threads=1, onnx_path=None):
        self.backend = backend
        if backend == "ort":
            import onnxruntime as ort
            o = ort.SessionOptions()
            o.intra_op_num_threads = threads
            o.inter_op_num_threads = 1
            o.log_severity_level = 3
            self.sess = ort.InferenceSession(onnx_path or os.environ.get("SLANET_ONNX", os.path.join(os.path.dirname(os.path.abspath(__file__)), "slanet_plus.onnx")), o, providers=["CPUExecutionProvider"])
        else:
            import paddle.inference as pi
            cfg = pi.Config(os.path.join(MODEL_DIR, "inference.json"), os.path.join(MODEL_DIR, "inference.pdiparams"))
            cfg.disable_gpu()
            cfg.set_cpu_math_library_num_threads(threads)
            cfg.disable_glog_info()
            cfg.disable_mkldnn()   # Paddle 3.3's oneDNN executor rejects this graph (ArrayAttribute<DoubleAttribute>)
            self.pred = pi.create_predictor(cfg)

    def raw(self, x):
        if self.backend == "ort":
            a, b = self.sess.run(None, {"x": x})
            return a, b
        h = self.pred.get_input_handle(self.pred.get_input_names()[0])
        h.reshape(x.shape)
        h.copy_from_cpu(x)
        self.pred.run()
        outs = [self.pred.get_output_handle(n).copy_to_cpu() for n in self.pred.get_output_names()]
        return outs[0], outs[1]

    def __call__(self, img):
        x, ori = preprocess(img)
        loc, probs = self.raw(x)
        return decode(loc, probs, ori)


# ---------------------------------------------------------------- matching (PaddleX table_recognition, v1)
def _distance(a, b):
    x1, y1, x2, y2 = a
    x3, y3, x4, y4 = b
    d = abs(x3 - x1) + abs(y3 - y1) + abs(x4 - x2) + abs(y4 - y2)
    return d + min(abs(x3 - x1) + abs(y3 - y1), abs(x4 - x2) + abs(y4 - y2))


def _iou(a, b):
    sa = (a[2] - a[0]) * (a[3] - a[1]); sb = (b[2] - b[0]) * (b[3] - b[1])
    l, r, t, btm = max(a[0], b[0]), min(a[2], b[2]), max(a[1], b[1]), min(a[3], b[3])
    if l >= r or t >= btm:
        return 0.0
    i = (r - l) * (btm - t)
    return i / (sa + sb - i)


def match(cells, ocr_boxes):
    """PaddleX match_table_and_ocr: {cell index: [ocr indices]} (each OCR box to the cell with the highest IoU, ties
    broken by the L1 distance)."""
    m = {}
    for i, ob in enumerate(ocr_boxes):
        d = [(_distance(cb, ob), 1.0 - _iou(cb, ob)) for cb in cells]
        j = d.index(sorted(d, key=lambda t: (t[1], t[0]))[0])
        m.setdefault(j, []).append(i)
    return m


def html(tokens, m, texts):
    """PaddleX get_html_result (without the <b> handling, which OCR text never carries), escaped."""
    out, k = [], 0
    for tag in tokens:
        if "</td>" in tag:
            if tag == "<td></td>":
                out.append("<td>")
            if k in m:
                parts = [texts[i].strip() for i in m[k]]
                out.append(_html.escape(" ".join(p for p in parts if p)))
            out.append("</td>")
            k += 1
        else:
            out.append(tag)
    return "<table>" + "".join(out) + "</table>"


def drop_empty_rows(h: str) -> str:
    """Rows whose cells are all empty (SLANet predicts a row that no OCR box landed in: a rule, a gap), when no cell
    of the table spans rows (removing a row would break a rowspan's count)."""
    import re
    if "rowspan" in h:
        return h
    return re.sub(r"<tr>(?:<td(?: colspan=\"\d+\")?></td>)+</tr>", "", h)


def cells_grid(tokens):
    """Per cell (in token order, = box order): (row, rowspan, colspan); and the row count."""
    import re
    cells, r, cur = [], -1, None
    for t in tokens:
        if t == "<tr>":
            r += 1
        elif t in ("<td", "<td></td>"):
            cur = [r, 1, 1]
            cells.append(cur)
        elif cur is not None and "rowspan" in t:
            cur[1] = int(re.findall(r"\d+", t)[0])
        elif cur is not None and "colspan" in t:
            cur[2] = int(re.findall(r"\d+", t)[0])
    return cells, r + 1


def match_aligned(tokens, cells_box, ocr_boxes, skip_pen=2.0):
    """Drift-tolerant matching (not PaddleX): SLANet's rows are taken from its tokens, and only its boxes' ORDER is
    trusted vertically.  OCR boxes are grouped into text lines (y overlap); a monotone alignment of lines to rows
    (dynamic programming: |line centre - row centre| in line heights, skip_pen per row left without a line) puts each
    line in a row; within the row each OCR box goes to the covering cell it overlaps most in x (else the nearest)."""
    grid, R = cells_grid(tokens)
    n = len(ocr_boxes)
    if n == 0 or R == 0 or len(grid) != len(cells_box):
        return match(cells_box, ocr_boxes)
    cb = np.asarray(cells_box, np.float64).reshape(-1, 4)
    ob = np.asarray(ocr_boxes, np.float64).reshape(-1, 4)
    lh = max(float(np.median(ob[:, 3] - ob[:, 1])), 1.0)
    # row centres: cells that start in the row and span one row; rows with none: from cells covering them
    ry = np.full(R, np.nan)
    for r in range(R):
        ys = [(cb[k, 1] + cb[k, 3]) / 2 for k, g in enumerate(grid) if g[0] == r and g[1] == 1]
        if not ys:
            ys = [cb[k, 1] + (cb[k, 3] - cb[k, 1]) * (r - g[0] + 0.5) / g[1] for k, g in enumerate(grid) if g[0] <= r < g[0] + g[1]]
        if ys:
            ry[r] = float(np.median(ys))
    if np.isnan(ry).all():
        return match(cells_box, ocr_boxes)
    idx = np.arange(R)
    ok = ~np.isnan(ry)
    ry = np.interp(idx, idx[ok], ry[ok])
    # text lines
    order = sorted(range(n), key=lambda i: ob[i, 1])
    lines, cur, y0, y1 = [], [], None, None
    for i in order:
        a, b = ob[i, 1], ob[i, 3]
        if cur and min(y1, b) - max(y0, a) > 0.5 * min(y1 - y0, b - a):
            cur.append(i); y0, y1 = min(y0, a), max(y1, b)
        else:
            if cur:
                lines.append(cur)
            cur, y0, y1 = [i], a, b
    lines.append(cur)
    ly = np.array([np.median([(ob[i, 1] + ob[i, 3]) / 2 for i in L]) for L in lines])
    Ln = len(lines)
    cost = np.abs(ly[:, None] - ry[None, :]) / lh
    INF = 1e18
    D = np.full((Ln, R), INF); B = np.zeros((Ln, R), np.int64)
    D[0] = cost[0] + skip_pen * idx
    for i in range(1, Ln):
        for r in range(R):
            best, arg = D[i - 1, r], r                       # same row (a cell with several lines)
            for q in range(r):
                v = D[i - 1, q] + skip_pen * (r - q - 1)
                if v < best:
                    best, arg = v, q
            D[i, r] = cost[i, r] + best
            B[i, r] = arg
    r = int(np.argmin(D[-1] + skip_pen * (R - 1 - idx)))
    rows = [0] * Ln
    for i in range(Ln - 1, -1, -1):
        rows[i] = r
        r = int(B[i, r])
    m = {}
    for L, r, y in zip(lines, rows, ly):
        cand = [k for k, g in enumerate(grid) if g[0] <= r < g[0] + g[1]]
        if not cand:
            continue
        dy = ry[r] - y   # the line moved onto its row's centre: SLANet's vertical drift removed
        for i in L:
            b = [ob[i, 0], ob[i, 1] + dy, ob[i, 2], ob[i, 3] + dy]
            d = [(_distance(cb[k], b), 1.0 - _iou(cb[k], b)) for k in cand]
            j = d.index(sorted(d, key=lambda t: (t[1], t[0]))[0])
            m.setdefault(cand[j], []).append(i)
    return m


def reading_order(boxes, ids):
    """ids (one per box) in reading order: lines by vertical overlap (> half the lower height), left to right."""
    order = sorted(range(len(ids)), key=lambda k: float(boxes[k][1]))
    lines, y0, y1 = [], None, None
    for k in order:
        a, b = float(boxes[k][1]), float(boxes[k][3])
        if lines and min(y1, b) - max(y0, a) > 0.5 * min(y1 - y0, b - a):
            lines[-1].append(k); y0, y1 = min(y0, a), max(y1, b)
        else:
            lines.append([k]); y0, y1 = a, b
    return [ids[k] for L in lines for k in sorted(L, key=lambda k: float(boxes[k][0]))]
