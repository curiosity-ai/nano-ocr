"""Single-operator models and their onnxruntime results, for OperatorParityTests: tests/fixtures/onnx_ops/<case>.onnx
and <case>.npz (`in.<input>`, `out.<output>`). They pin the corner cases of the operators the interpreter added for
Myna's models that the recorded runs do not reach: Pad's edge and reflect modes and negative pads, ScatterElements'
reductions, TopK's smallest-first order and ties, GatherElements on a middle axis, NonZero, Max/Min broadcasting,
the comparison operators, and com.microsoft.Attention's mask forms.

  python tools/reference/dump_onnx_ops.py [--out DIR]
"""
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
T = {np.float32: TensorProto.FLOAT, np.int64: TensorProto.INT64, np.bool_: TensorProto.BOOL, np.int32: TensorProto.INT32}


def model(nodes, inputs, outputs, initializers=(), ms=False):
    g = helper.make_graph(nodes, "g",
                          [helper.make_tensor_value_info(n, T[a.dtype.type], None) for n, a in inputs.items()],
                          [helper.make_tensor_value_info(n, t, None) for n, t in outputs],
                          initializer=list(initializers))
    ops = [helper.make_opsetid("", 17)] + ([helper.make_opsetid("com.microsoft", 1)] if ms else [])
    m = helper.make_model(g, opset_imports=ops)
    m.ir_version = 8
    return m, inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "onnx_ops"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in os.listdir(a.out):
        os.remove(os.path.join(a.out, name))
    rng = np.random.default_rng(7)
    f = lambda *s: rng.standard_normal(s).astype(np.float32)
    i64 = lambda v: np.array(v, dtype=np.int64)
    F, I, B = TensorProto.FLOAT, TensorProto.INT64, TensorProto.BOOL
    cases = {}

    x = f(2, 3, 4, 5)
    for mode in ["constant", "edge", "reflect"]:
        cases[f"pad_{mode}"] = (model([helper.make_node("Pad", ["x", "p", "v"] if mode == "constant" else ["x", "p"], ["y"], mode=mode)],
                                      {"x": x, "p": i64([0, 1, 2, 3, 0, 2, 1, 4])} | ({"v": np.array(1.5, np.float32)} if mode == "constant" else {}),
                                      [("y", F)]))
    cases["pad_negative"] = (model([helper.make_node("Pad", ["x", "p"], ["y"])], {"x": x, "p": i64([0, -1, 1, -2, 0, 1, -1, 2])}, [("y", F)]))
    cases["pad_bool"] = (model([helper.make_node("Pad", ["x", "p"], ["y"])],
                               {"x": rng.random((3, 7)) > 0.5, "p": i64([0, 2, 1, 3])}, [("y", B)]))

    data = f(3, 5, 4)
    for red in ["none", "add", "mul", "max", "min"]:
        idx = rng.integers(-5, 5, (3, 6, 4)).astype(np.int64) if red != "none" else np.stack([rng.permutation(5)[:4] for _ in range(12)]).reshape(3, 4, 4).astype(np.int64)
        cases[f"scatter_elements_{red}"] = (model([helper.make_node("ScatterElements", ["d", "i", "u"], ["y"], axis=1, reduction=red)],
                                                  {"d": data, "i": idx, "u": f(*idx.shape)}, [("y", F)]))
    cases["scatter_elements_int_last"] = (model([helper.make_node("ScatterElements", ["d", "i", "u"], ["y"], axis=-1, reduction="add")],
                                                {"d": i64(rng.integers(0, 9, (4, 6))), "i": i64(rng.integers(0, 6, (4, 9))), "u": i64(rng.integers(0, 9, (4, 9)))}, [("y", I)]))
    cases["gather_elements_mid"] = (model([helper.make_node("GatherElements", ["d", "i"], ["y"], axis=1)],
                                          {"d": data, "i": i64(rng.integers(-5, 5, (2, 7, 3)))}, [("y", F)]))

    ties = np.round(f(4, 3, 30) * 2) / 2
    for largest in [1, 0]:
        for axis in [-1, 1]:
            cases[f"topk_l{largest}_a{axis}"] = (model([helper.make_node("TopK", ["x", "k"], ["v", "i"], axis=axis, largest=largest, sorted=1)],
                                                       {"x": ties, "k": i64([3 if axis == 1 else 7])}, [("v", F), ("i", I)]))
    cases["topk_large_k"] = (model([helper.make_node("TopK", ["x", "k"], ["v", "i"], axis=-1)], {"x": ties, "k": i64([25])}, [("v", F), ("i", I)]))

    cases["nonzero"] = (model([helper.make_node("NonZero", ["x"], ["y"])], {"x": f(3, 4, 5) > 0.3}, [("y", I)]))
    cases["nonzero_float"] = (model([helper.make_node("NonZero", ["x"], ["y"])], {"x": np.where(f(6, 5) > 0, f(6, 5), 0).astype(np.float32)}, [("y", I)]))
    cases["max_broadcast3"] = (model([helper.make_node("Max", ["a", "b", "c"], ["y"])], {"a": f(3, 1, 5), "b": f(4, 1), "c": f(1, 4, 5)}, [("y", F)]))
    cases["min_int"] = (model([helper.make_node("Min", ["a", "b"], ["y"])], {"a": i64(rng.integers(-9, 9, (3, 4))), "b": i64(rng.integers(-9, 9, (4,)))}, [("y", I)]))
    q = np.round(f(3, 4) * 2) / 2
    for op in ["LessOrEqual", "GreaterOrEqual", "Less", "Greater", "Equal"]:
        cases[f"compare_{op}"] = (model([helper.make_node(op, ["a", "b"], ["y"])], {"a": q, "b": np.round(f(4) * 2) / 2}, [("y", B)]))
    cases["reduce_min_l2"] = (model([helper.make_node("ReduceMin", ["x"], ["a"], axes=[1], keepdims=0), helper.make_node("ReduceL2", ["x"], ["b"], axes=[0, 2], keepdims=1),
                                     helper.make_node("ReduceSum", ["x", "ax"], ["c"], keepdims=0)],
                                    {"x": f(4, 5, 6), "ax": i64([1])}, [("a", F), ("b", F), ("c", F)]))
    cases["log_sigmoid"] = (model([helper.make_node("Sigmoid", ["x"], ["s"]), helper.make_node("Log", ["s"], ["y"])],
                                  {"x": np.linspace(-20, 20, 1001, dtype=np.float32)}, [("s", F), ("y", F)]))

    # com.microsoft.Attention: [B, S, D] with packed weights, and each mask form ORT's PrepareMask accepts.
    bsz, seq, d, heads = 2, 7, 16, 4
    w, bias = f(d, 3 * d) * 0.3, f(3 * d) * 0.1
    inits = [helper.make_tensor("w", F, w.shape, w.ravel()), helper.make_tensor("b", F, bias.shape, bias.ravel())]
    xin = f(bsz, seq, d)
    masks = {"none": None,
             "raw2d": (rng.random((bsz, seq)) > 0.3).astype(np.int32),
             "raw3d": (rng.random((bsz, seq, seq)) > 0.3).astype(np.int32),
             "lengths": np.array([5, 7], np.int32),
             "end_start": np.array([6, 7, 1, 2], np.int32)}
    for name, mask in masks.items():
        inputs = {"x": xin} | ({} if mask is None else {"m": mask})
        node = helper.make_node("Attention", ["x", "w", "b"] + ([] if mask is None else ["m"]), ["y"], domain="com.microsoft", num_heads=heads)
        cases[f"attention_{name}"] = (model([node], inputs, [("y", F)], inits, ms=True))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    for name, (m, feeds) in cases.items():
        onnx.save(m, os.path.join(a.out, name + ".onnx"))
        sess = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        outs = sess.run(None, feeds)
        arrays = {f"in.{k}": v for k, v in feeds.items()}
        arrays.update({f"out.{o.name}": v for o, v in zip(sess.get_outputs(), outs)})
        np.savez(os.path.join(a.out, name + ".npz"), **arrays)
        print(name, {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
