"""Split the fixed SLANet_plus graph (fix_onnx.py) at its Loop into three plain graphs, so an ONNX interpreter without
Loop can run it with the loop driven by the caller:

  encoder.onnx  x -> the Loop's initial values (cond, 9 carried) and the outer values the body reads
  step.onnx     the Loop body: (iter, cond, carried..., outer...) -> (cond', carried'...)
  post.onnx     the carried values after the loop -> fetch_name_0 (cell boxes), fetch_name_1 (structure probs)

    python split_loop.py FIXED.onnx OUTDIR      (writes OUTDIR/{encoder,step,post}.onnx and OUTDIR/loop.json)
"""
import json
import os
import sys

import onnx
from onnx import helper


def defined_names(g):
    d = {i.name for i in g.input} | {x.name for x in g.initializer}
    for n in g.node:
        d |= set(n.output)
    return d


def free_names(g, outer_defined=frozenset()):
    d = defined_names(g) | set(outer_defined)
    free = []
    for n in g.node:
        for i in n.input:
            if i and i not in d and i not in free:
                free.append(i)
        for a in n.attribute:
            if a.g is not None and a.g.node:
                for i in free_names(a.g, d):
                    if i not in free:
                        free.append(i)
    return free


TYPES = {}


def vi(name):
    t = TYPES.get(name)
    if t is None:   # untyped intermediates of this export are float tensors (the encoder's features)
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
    # element type only: the loop's carried values change rank after the first step (a [] start, a [B, 50] value)
    return helper.make_tensor_value_info(name, t.tensor_type.elem_type, None)


def main(src, out):
    m = onnx.load(src)
    g = m.graph
    k = next(i for i, n in enumerate(g.node) if n.op_type == "Loop")
    loop = g.node[k]
    body = next(a for a in loop.attribute if a.name == "body").g
    inits = {x.name: x for x in g.initializer}
    for v in list(g.input) + list(g.output) + list(g.value_info) + list(body.input) + list(body.output) + list(body.value_info):
        TYPES[v.name] = v.type
    for a, b in zip(loop.input[1:], body.input[1:]):      # the loop's initial values have the body inputs' types
        TYPES.setdefault(a, b.type)
    for a, b in zip(loop.output, body.output[1:]):
        TYPES.setdefault(a, b.type)
    before, after = list(g.node[:k]), list(g.node[k + 1:])
    # outer constants defined by Constant nodes are copied where they are used
    const_nodes = {o: n for n in g.node if n.op_type == "Constant" for o in n.output}

    body_free = [f for f in free_names(body) if f not in inits]
    body_free_consts = [f for f in body_free if f in const_nodes]
    body_free_vals = [f for f in body_free if f not in const_nodes]
    loop_in = [i for i in loop.input[1:]]          # cond + carried (M is empty)
    enc_out = list(dict.fromkeys(loop_in + body_free_vals))

    def model(nodes, inputs, outputs, init_names, name):
        gg = helper.make_graph(nodes, name, [vi(i) for i in inputs], [vi(o) for o in outputs],
                               [inits[x] for x in init_names if x in inits])
        mm = helper.make_model(gg, opset_imports=m.opset_import, ir_version=m.ir_version)
        return mm

    def used_inits(nodes, extra=()):
        names = set(extra)
        for n in nodes:
            names |= set(n.input)
            for a in n.attribute:
                if a.g is not None and a.g.node:
                    names |= set(free_names(a.g))
        return [x for x in inits if x in names]

    enc = model(before, [i.name for i in g.input], enc_out, used_inits(before), "slanet_encoder")
    step_nodes = [const_nodes[c] for c in body_free_consts] + list(body.node)
    step_inputs = [i.name for i in body.input] + body_free_vals
    step = helper.make_graph(step_nodes, "slanet_step", [vi(i) for i in step_inputs], [vi(o.name) for o in body.output],
                             list(body.initializer) + [inits[x] for x in used_inits(body.node) if x in inits])
    step = helper.make_model(step, opset_imports=m.opset_import, ir_version=m.ir_version)
    post_free = [f for f in free_names(helper.make_graph(after, "p", [], [])) if f not in inits]
    post_consts = [f for f in post_free if f in const_nodes]
    post_vals = [f for f in post_free if f not in const_nodes]
    post = model([const_nodes[c] for c in post_consts] + after, post_vals, [o.name for o in g.output], used_inits(after), "slanet_post")
    os.makedirs(out, exist_ok=True)
    for name, mm in (("encoder", enc), ("step", step), ("post", post)):
        onnx.save(mm, os.path.join(out, name + ".onnx"))
    json.dump({"loop_inputs": loop_in, "loop_outputs": list(loop.output), "body_inputs": [i.name for i in body.input],
               "body_outputs": [o.name for o in body.output], "body_outer": body_free_vals, "post_inputs": post_vals},
              open(os.path.join(out, "loop.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
