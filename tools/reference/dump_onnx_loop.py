"""Small ONNX `Loop` graphs and onnxruntime's outputs for them: tests/fixtures/onnx_loop/<case>.onnx and <case>.npz
(`in.<input>`, `out.<output>`), for OperatorParityTests' Loop cases (SLANet_plus's decoder is the one Loop a shipped
model has; these cover the forms it does not: a trip count, zero iterations, a carried value that changes shape).

  python tools/reference/dump_onnx_loop.py [--out DIR]
"""
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as h, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def vi(name, t, shape=None):
    return h.make_tensor_value_info(name, t, shape)


def const(name, arr):
    return h.make_node("Constant", [], [name], value=numpy_helper.from_array(np.asarray(arr), name))


def trip_count():
    """M = n; acc += x * (i + 1) with x read from the outer scope; cond passed through."""
    body = h.make_graph([
        h.make_node("Cast", ["i"], ["fi"], to=T.FLOAT),
        const("one", np.array(1.0, np.float32)),
        h.make_node("Add", ["fi", "one"], ["k"]),
        h.make_node("Mul", ["x", "k"], ["xk"]),
        h.make_node("Add", ["acc", "xk"], ["acc_out"]),
        h.make_node("Identity", ["c"], ["c_out"]),
    ], "body", [vi("i", T.INT64, []), vi("c", T.BOOL, []), vi("acc", T.FLOAT, None)],
        [vi("c_out", T.BOOL, []), vi("acc_out", T.FLOAT, None)])
    g = h.make_graph([
        const("t", np.array(True)),
        h.make_node("Loop", ["n", "t", "acc0"], ["acc"], body=body),
    ], "trip", [vi("n", T.INT64, []), vi("x", T.FLOAT, [3]), vi("acc0", T.FLOAT, [3])], [vi("acc", T.FLOAT, None)])
    feeds = {"n": np.array(4, np.int64), "x": np.array([1, 2, 3], np.float32), "acc0": np.zeros(3, np.float32)}
    zero = dict(feeds, n=np.array(0, np.int64))
    return g, [feeds, zero]


def condition():
    """No trip count: s = s * 2 while sum(s) < limit; the carried history grows by one row a step (its rank changes
    after the first step, as SLANet's does: [] -> [k, 2]); a nested If picks the increment from the step parity."""
    then_g = h.make_graph([const("a", np.array([1.0, 0.0], np.float32))], "then", [], [vi("a", T.FLOAT, [2])])
    else_g = h.make_graph([const("b", np.array([0.0, 1.0], np.float32))], "else", [], [vi("b", T.FLOAT, [2])])
    body = h.make_graph([
        const("two", np.array(2, np.int64)), const("zero", np.array(0, np.int64)),
        h.make_node("Mod", ["i", "two"], ["par"]),
        h.make_node("Equal", ["par", "zero"], ["even"]),
        h.make_node("If", ["even"], ["inc"], then_branch=then_g, else_branch=else_g),
        h.make_node("Add", ["s", "inc"], ["s1"]),
        const("f2", np.array(2.0, np.float32)),
        h.make_node("Mul", ["s1", "f2"], ["s_out"]),
        const("shape12", np.array([1, 2], np.int64)),
        h.make_node("Reshape", ["s_out", "shape12"], ["row"]),
        h.make_node("Shape", ["hist"], ["hs"]),
        h.make_node("Shape", ["hs"], ["hr1"]),
        h.make_node("Squeeze", ["hr1"], ["hr"]),
        h.make_node("Equal", ["hr", "zero"], ["first"]),
        h.make_node("If", ["first"], ["hist_out"],
                    then_branch=h.make_graph([h.make_node("Identity", ["row"], ["r0"])], "t2", [], [vi("r0", T.FLOAT, None)]),
                    else_branch=h.make_graph([h.make_node("Concat", ["hist", "row"], ["r1"], axis=0)], "e2", [], [vi("r1", T.FLOAT, None)])),
        h.make_node("ReduceSum", ["s_out"], ["tot"], keepdims=0),
        h.make_node("Less", ["tot", "limit"], ["c_out"]),
    ], "body", [vi("i", T.INT64, []), vi("c", T.BOOL, []), vi("s", T.FLOAT, None), vi("hist", T.FLOAT, None)],
        [vi("c_out", T.BOOL, []), vi("s_out", T.FLOAT, None), vi("hist_out", T.FLOAT, None)])
    g = h.make_graph([
        h.make_node("Loop", ["", "go", "s0", "h0"], ["s", "hist"], body=body),
    ], "cond", [vi("go", T.BOOL, []), vi("s0", T.FLOAT, [2]), vi("h0", T.FLOAT, []), vi("limit", T.FLOAT, [])],
        [vi("s", T.FLOAT, None), vi("hist", T.FLOAT, None)])
    feeds = {"go": np.array(True), "s0": np.array([0.5, 0.25], np.float32), "h0": np.array(0, np.float32),
             "limit": np.array(100.0, np.float32)}
    stopped = dict(feeds, go=np.array(False))
    return g, [feeds, stopped]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "onnx_loop"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, make in (("trip", trip_count), ("cond", condition)):
        g, cases = make()
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
        m.ir_version = 8
        path = os.path.join(a.out, name + ".onnx")
        onnx.save(m, path)
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        for k, feeds in enumerate(cases):
            outs = s.run(None, feeds)
            arrays = {f"in.{n}": v for n, v in feeds.items()} | {f"out.{o.name}": v for o, v in zip(s.get_outputs(), outs)}
            np.savez(os.path.join(a.out, f"{name}_{k}.npz"), **arrays)
            print(name, k, {o.name: v.tolist() for o, v in zip(s.get_outputs(), outs)})


if __name__ == "__main__":
    main()
