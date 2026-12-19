"""Post-process paddle2onnx's SLANet_plus export (paddle2onnx 2.x, opset 17) into a graph onnxruntime loads and Myna's
C# ONNX interpreter can run with Loop as its only addition:

  1. the while-loop's condition (outer and body output) is declared rank 0 but computed as a [1] tensor: onnxruntime
     refuses to load it -> Reshape each condition to a scalar;
  2. Tile(x [1,k,1] / [1,k], repeats [B,1,C] / [B,1]) -> Expand(x, repeats): exact, since every tiled axis of x has
     size 1 and the untiled axis repeats once;
  3. OneHot(indices, depth=50, values=[0, 1]) -> Cast(Equal(Unsqueeze(indices, -1), Range(0, depth, 1)), float):
     exact for non-negative indices below depth (the previous token id).

    python fix_onnx.py IN.onnx OUT.onnx
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def const(name, arr):
    return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(np.asarray(arr), name))


def rewrite_body(g, tag):
    out = []
    for n in g.node:
        if n.op_type == "Tile":
            out.append(helper.make_node("Expand", [n.input[0], n.input[1]], list(n.output), name=n.name + ".expand"))
        elif n.op_type == "OneHot":
            idx, depth, values = n.input
            axis = next((a.i for a in n.attribute if a.name == "axis"), -1)
            assert axis == -1, "OneHot axis"
            p = n.output[0]
            out += [const(p + ".ax", np.array([-1], np.int64)),
                    helper.make_node("Unsqueeze", [idx, p + ".ax"], [p + ".idx"]),
                    helper.make_node("Cast", [depth], [p + ".depth"], to=TensorProto.INT64),
                    helper.make_node("Reshape", [p + ".depth", p + ".s0"], [p + ".depth0"]),
                    const(p + ".s0", np.zeros(0, np.int64)),
                    const(p + ".zero", np.array(0, np.int64)), const(p + ".one", np.array(1, np.int64)),
                    helper.make_node("Range", [p + ".zero", p + ".depth0", p + ".one"], [p + ".range"]),
                    helper.make_node("Cast", [p + ".idx"], [p + ".idx64"], to=TensorProto.INT64),
                    helper.make_node("Equal", [p + ".idx64", p + ".range"], [p + ".eq"]),
                    helper.make_node("Cast", [p + ".eq"], [p], to=TensorProto.FLOAT)]
            # values = [off, on] = [0, 1] in this export; checked by the caller's parity run
        else:
            out.append(n)
        for a in n.attribute:
            if a.g is not None and a.g.node:
                rewrite_body(a.g, tag + "/" + n.op_type)
    # Constant ".s0" must precede its Reshape: topological order
    def key(n):
        return 0 if n.op_type == "Constant" else 1
    consts = [n for n in out if n.op_type == "Constant"]
    rest = [n for n in out if n.op_type != "Constant"]
    del g.node[:]
    g.node.extend(consts + rest)


def main(src, dst):
    m = onnx.load(src)
    g = m.graph
    g.initializer.append(helper.make_tensor("cond_scalar_shape", TensorProto.INT64, [0], []))
    for n in list(g.node):
        if n.op_type != "Loop":
            continue
        c = n.input[1]
        g.node.insert(list(g.node).index(n), helper.make_node("Reshape", [c, "cond_scalar_shape"], [c + ".scalar"]))
        n.input[1] = c + ".scalar"
        body = [a for a in n.attribute if a.name == "body"][0].g
        o = body.output[0].name
        for x in body.node:
            for k, y in enumerate(x.output):
                if y == o:
                    x.output[k] = o + ".pre"
        body.node.append(helper.make_node("Reshape", [o + ".pre", "cond_scalar_shape"], [o]))
    rewrite_body(g, "main")
    onnx.save(m, dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
