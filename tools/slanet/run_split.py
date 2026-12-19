"""Run SLANet_plus as split_loop.py's three graphs with the loop driven here (what a Loop-less interpreter does), and
compare with the single fixed graph.  python run_split.py SPLIT_DIR FIXED.onnx IMAGE..."""
import json, os, sys
import cv2, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slanet import preprocess


def sess(p):
    o = ort.SessionOptions(); o.log_severity_level = 3
    return ort.InferenceSession(p, o, providers=["CPUExecutionProvider"])


def run_split(d, x, enc, step, post, meta):
    names = [o.name for o in enc.get_outputs()]
    ev = dict(zip(names, enc.run(None, {"x": x})))
    cond = ev[meta["loop_inputs"][0]]
    carried = [ev[n] for n in meta["loop_inputs"][1:]]
    outer = {n: ev[n] for n in meta["body_outer"]}
    it, steps = 0, 0
    while bool(np.asarray(cond).reshape(-1)[0]):
        feed = {meta["body_inputs"][0]: np.array([it], np.int64), meta["body_inputs"][1]: np.asarray(cond).reshape(())}
        feed.update({n: v for n, v in zip(meta["body_inputs"][2:], carried)})
        feed.update(outer)
        r = step.run(None, feed)
        cond, carried = r[0], r[1:]
        it += 1
    fin = dict(zip(meta["loop_outputs"], carried))
    return post.run(None, {n: fin[n] for n in meta["post_inputs"]}), it


if __name__ == "__main__":
    d, full = sys.argv[1], sys.argv[2]
    meta = json.load(open(os.path.join(d, "loop.json")))
    enc, step, post, ref = (sess(os.path.join(d, f"{n}.onnx")) for n in ("encoder", "step", "post")) + (sess(full),) if False else \
        (sess(os.path.join(d, "encoder.onnx")), sess(os.path.join(d, "step.onnx")), sess(os.path.join(d, "post.onnx")), sess(full))
    for f in sys.argv[3:]:
        x, _ = preprocess(cv2.imread(f))
        (a, b), it = run_split(d, x, enc, step, post, meta)
        a0, b0 = ref.run(None, {"x": x})
        print(os.path.basename(f)[:40], "steps", it, a.shape, b.shape, "max|d|", float(np.abs(a - a0).max()), float(np.abs(b - b0).max()))
