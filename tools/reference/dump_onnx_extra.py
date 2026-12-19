"""ONNX Runtime runs the corpus never makes, for the interpreter's parity test: tests/fixtures/onnx_extra/ with
NNNNN_<model>.npz (`in.<input>`, `out.<output>`, as trace_models.py writes them) and index.json.

The graph models (wordgraph_mt, wordgraph_tab, glyphtree_mt) choose between two subgraphs with `If (N <= 1600)`:
a dense one and a gathered one. No corpus page has more than 1600 words, so the gathered branch never runs in the
trace. Here the largest recorded input of each is tiled k times (the neighbour indices of copy c offset by c·N) to
N > 1600, and once more to just under the threshold, and the result is recorded from onnxruntime.

  python tools/reference/dump_onnx_extra.py [--models DIR] [--trace DIR] [--out DIR]
"""
import argparse
import glob
import json
import os

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def largest(trace, model):
    best = None
    for idx in sorted(glob.glob(os.path.join(trace, "*", "index.json"))):
        for e in json.load(open(idx)):
            if e["model"] == model:
                n = e["inputs"]["in.feats"][1][1]
                if best is None or n > best[0]:
                    best = (n, os.path.join(os.path.dirname(idx), e["file"]))
    return best[1]


def tile(feeds, copies, limit=None):
    n = feeds["feats"].shape[1]
    out = {}
    for k, v in feeds.items():
        if v.ndim >= 2 and v.shape[0] == 1 and v.shape[1] == n:
            parts = [v + c * n if k == "nb" else v for c in range(copies)]
            t = np.concatenate(parts, axis=1)
            out[k] = t[:, :limit] if limit else t
        else:
            out[k] = v
    if limit:
        # Neighbours past the cut point at nothing: send them to node 0 and mask them off.
        bad = out["nb"] >= limit
        out["nb"] = np.where(bad, 0, out["nb"]).astype(out["nb"].dtype)
        out["nbm"] = out["nbm"] & ~bad
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--trace", default=os.path.join(DOTNET, "tests", "fixtures", "trace"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "onnx_extra"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):
        os.remove(os.path.join(a.out, f))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    index, seq = [], 0
    for model in ["wordgraph_mt.onnx", "wordgraph_tab.onnx", "glyphtree_mt.onnx"]:
        sess = ort.InferenceSession(os.path.join(a.models, model), opts, providers=["CPUExecutionProvider"])
        src = np.load(largest(a.trace, model))
        feeds = {k[3:]: src[k] for k in src.files if k.startswith("in.")}
        n = feeds["feats"].shape[1]
        for limit in [1600, 1601, 2000]:
            copies = -(-limit // n)
            f = tile(feeds, copies, limit)
            names = [o.name for o in sess.get_outputs()]
            out = sess.run(names, f)
            arrays = {f"in.{k}": v for k, v in f.items()}
            arrays.update({f"out.{k}": np.asarray(v) for k, v in zip(names, out)})
            fn = f"{seq:05d}_{model[:-5]}.npz"
            np.savez_compressed(os.path.join(a.out, fn), **arrays)
            index.append({"seq": seq, "file": fn, "model": model,
                          "inputs": {k: [str(v.dtype), list(v.shape)] for k, v in arrays.items() if k.startswith("in.")},
                          "outputs": {k: [str(v.dtype), list(v.shape)] for k, v in arrays.items() if k.startswith("out.")}})
            print(fn, "N =", limit)
            seq += 1
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
