"""Records every ONNX Runtime run the Python pipeline makes on a document: tests/fixtures/trace/<doc>/NNNN_<model>.npz
with `in.<input>` and `out.<output>` arrays, plus index.json (sequence, model file, input / output names and shapes).

These recordings let each stage be validated in two halves, independently of the ONNX interpreter:
  pre-processing   the C# stage must build the same model inputs Python fed to ORT
  post-processing  the C# stage, replaying ORT's recorded outputs (ReplaySession), must give Python's result
and the interpreter itself is validated by running the recorded inputs and comparing to the recorded outputs.

Also writes <doc>.json / <doc>.html: the pipeline's final output for the end-to-end test.

  python tools/reference/trace_models.py [docs...] [--models DIR] [--out DIR]
Defaults: every file in tests/data, the model folder from NANO_MODELS (or src/NanoOcr.Models/Models), tests/fixtures/trace.
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
MYNA_SRC = os.environ.get("MYNA_OCR_SRC") or os.path.normpath(os.path.join(DOTNET, "..", "myna-ocr"))  # a checkout of the upstream Myna OCR repository
sys.path.insert(0, MYNA_SRC)

_state = {"dir": None, "seq": 0, "index": []}
_Base = ort.InferenceSession


class Recording(_Base):
    def __init__(self, path_or_bytes, *a, **k):
        super().__init__(path_or_bytes, *a, **k)
        self._model = os.path.basename(path_or_bytes) if isinstance(path_or_bytes, str) else "bytes.onnx"

    def run(self, output_names, input_feed, run_options=None):
        out = super().run(output_names, input_feed, run_options)
        if _state["dir"] is not None:
            names = list(output_names) if output_names else [o.name for o in self.get_outputs()]
            seq = _state["seq"]; _state["seq"] += 1
            arrays = {f"in.{k}": np.asarray(v) for k, v in input_feed.items()}
            arrays.update({f"out.{n}": np.asarray(v) for n, v in zip(names, out)})
            fn = f"{seq:05d}_{self._model[:-5]}.npz"
            np.savez_compressed(os.path.join(_state["dir"], fn), **arrays)
            _state["index"].append({"seq": seq, "file": fn, "model": self._model,
                                    "inputs": {k: [str(v.dtype), list(v.shape)] for k, v in arrays.items() if k.startswith("in.")},
                                    "outputs": {k: [str(v.dtype), list(v.shape)] for k, v in arrays.items() if k.startswith("out.")}})
        return out


ort.InferenceSession = Recording


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "trace"))
    a = ap.parse_args()
    docs = a.docs or sorted(os.path.join(DOTNET, "tests", "data", f) for f in os.listdir(os.path.join(DOTNET, "tests", "data")))
    from myna_ocr import Converter
    from myna_ocr.export import page_json
    conv = Converter(a.models, threads=1)
    for doc in docs:
        name = os.path.splitext(os.path.basename(doc))[0]
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        _state.update(dir=d, seq=0, index=[])
        pages = []
        for index, page in conv.convert(doc):
            pages.append({"index": index, "html": page.html, "json": page_json(page, index)})
        _state["dir"] = None
        json.dump(_state["index"], open(os.path.join(d, "index.json"), "w"), indent=1)
        json.dump(pages, open(os.path.join(d, "pages.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        print(f"{name}: {len(pages)} pages, {_state['seq']} model runs")


if __name__ == "__main__":
    main()
