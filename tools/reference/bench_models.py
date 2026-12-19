"""Times onnxruntime on two recorded runs per model (the runs of median and of largest input size in
tests/fixtures/trace), single-threaded, warm, best of N — the reference column for ModelBenchTests, which times the
C# interpreter on the same runs. Writes tests/fixtures/bench/runs.json ("<model> median|largest" -> [model, run file]) and prints a table.

  python tools/reference/bench_models.py [--runs 7] [--threads 1]
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--trace", default=os.path.join(DOTNET, "tests", "fixtures", "trace"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "bench"))
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    by_model = {}
    for idx in sorted(glob.glob(os.path.join(a.trace, "*", "index.json"))):
        for e in json.load(open(idx)):
            size = sum(int(np.prod(s)) for _, s in e["inputs"].values())
            by_model.setdefault(e["model"], []).append((size, os.path.join(os.path.dirname(idx), e["file"])))
    chosen = {}
    for model, runs in sorted(by_model.items()):
        runs.sort()
        chosen[f"{model} median"] = [model, runs[len(runs) // 2][1]]
        if runs[-1][1] != runs[len(runs) // 2][1]:
            chosen[f"{model} largest"] = [model, runs[-1][1]]
    # The graph models' gathered branch (N > 1600), from dump_onnx_extra.py, when it has been run.
    extra = os.path.join(os.path.dirname(a.trace), "onnx_extra", "index.json")
    if os.path.exists(extra):
        for e in json.load(open(extra)):
            if e["inputs"]["in.feats"][1][1] == 2000:
                chosen[f"{e['model']} N=2000"] = [e["model"], os.path.join(os.path.dirname(extra), e["file"])]
    os.makedirs(a.out, exist_ok=True)
    json.dump(chosen, open(os.path.join(a.out, "runs.json"), "w"), indent=1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = a.threads
    opts.inter_op_num_threads = 1
    results = {}
    sessions = {}
    for key, (model, run) in chosen.items():
        if model not in sessions:
            sessions[model] = ort.InferenceSession(os.path.join(a.models, model), opts, providers=["CPUExecutionProvider"])
        sess = sessions[model]
        z = np.load(run)
        feeds = {k[3:]: z[k] for k in z.files if k.startswith("in.")}
        sess.run(None, feeds)
        times = []
        for _ in range(a.runs):
            t = time.perf_counter()
            sess.run(None, feeds)
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        shapes = " ".join(f"{k}{list(v.shape)}" for k, v in feeds.items())
        results[key] = {"best": times[0], "median": times[len(times) // 2], "run": run}
        print(f"{key:32s} best {times[0]:9.2f} ms  median {times[len(times) // 2]:9.2f} ms  {os.path.relpath(run, a.trace)}  {shapes}")
    json.dump(results, open(os.path.join(a.out, f"ort_t{a.threads}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
