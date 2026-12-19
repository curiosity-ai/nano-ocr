"""Fixtures for RecognitionTests (tests/fixtures/recognition/): every RoutedRecognizer call the pipeline makes on the corpus.

Per document <doc>/:
  calls.json         one entry per RoutedRecognizer.__call__, in order: the number of crops, which hi / tall crops were cut
                     (their arrays are in the call's npz), the result [(text, conf, xs)], last_src, last_alt, last_hwp
  call_NNNN.npz      crop.<i> (float32 [32, w]), hi.<i> / tall.<i> (the hi / tall crops the call used, float32 [48, w])
  geometry.json      every line_geometry(centre, H) call: centre, H (and its Python type), the result
Plus, once:
  state.json         module state after the recognizer is built: lexicon._cyrillic_greek, the routing configuration
  lower.json         str.lower() of every code point whose lower case is not itself (the C# port's PyLower)
  words.json         lexicon probes: suspicious / line_needs / membership / prefix answers on the corpus readings
  log1p.npz          math.log1p on 450,000 arguments (the lexicon's log-sum-exp), as int64 bit patterns

  python tools/reference/dump_recognition.py [docs...] [--models DIR] [--out DIR]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def _arr(v):
    return v.get() if hasattr(v, "get") else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", nargs="*")
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "recognition"))
    a = ap.parse_args()
    data = os.path.join(DOTNET, "tests", "data")
    if not os.path.isdir(data):
        data = os.environ.get("NANO_DOCUMENTS", data)
    docs = a.docs or sorted(os.path.join(data, f) for f in os.listdir(data))

    from myna_ocr import Converter, lexicon, route
    state = {"dir": None, "calls": [], "geo": [], "texts": []}
    orig_call = route.RoutedRecognizer.__call__
    orig_geo = route.RoutedRecognizer.line_geometry

    def call(self, crops, hi=None):
        n = len(state["calls"])
        arrays = {}
        for i, c in enumerate(crops):
            assert c.dtype == np.float32 and c.ndim == 2, (c.dtype, c.shape)
            arrays[f"crop.{i}"] = np.array(c)
        tall = self.tall
        res = orig_call(self, crops, hi)
        his, talls = [], []
        if hi is not None:
            for i, h in enumerate(hi):
                v = getattr(h, "_v", None) if hasattr(h, "get") else h
                if v is not None:
                    arrays[f"hi.{i}"] = np.array(v, np.float32); his.append(i)
        if tall is not None:
            for i, t in enumerate(tall):
                v = getattr(t, "_v", None) if hasattr(t, "get") else t
                if v is not None:
                    arrays[f"tall.{i}"] = np.array(v, np.float32); talls.append(i)
        if state["dir"] is not None:
            np.savez_compressed(os.path.join(state["dir"], f"call_{n:04d}.npz"), **arrays)
            alt = {str(k): [v[0], float(v[1]), [float(x) for x in v[2]]] for k, v in (self.last_alt or {}).items()}
            state["calls"].append({
                "n": len(crops), "hi": None if hi is None else len(hi), "hi_used": his,
                "tall": None if tall is None else len(tall), "tall_used": talls,
                "out": [[t, float(c), [float(x) for x in xs]] for t, c, xs in res],
                "src": list(self.last_src), "alt": alt, "hwp": self.last_hwp})
            state["texts"].extend(t for t, _, _ in res)
        return res

    def geo(self, centre, H):
        c2, H2 = orig_geo(self, centre, H)
        if state["dir"] is not None:
            c = np.asarray(centre)
            state["geo"].append({"centre": [float(v) for v in c.reshape(-1)], "dtype": str(c.dtype), "H": float(H),
                                 "Htype": type(H).__name__, "out": [float(v) for v in np.asarray(c2).reshape(-1)],
                                 "outdtype": str(np.asarray(c2).dtype), "H2": float(H2), "H2type": type(H2).__name__})
        return c2, H2

    route.RoutedRecognizer.__call__ = call
    route.RoutedRecognizer.line_geometry = geo
    os.makedirs(a.out, exist_ok=True)
    conv = Converter(a.models, threads=1)
    rec = conv.rec
    json.dump({"cyrillic_greek": lexicon._cyrillic_greek, "hi": rec.hi, "experts": rec.experts,
               "recs": sorted(rec.recs), "r6": rec.r6 is not None, "gate": getattr(rec, "gate", None) is not None,
               "variant": rec.variant is not None, "h_twin": getattr(rec.recs["H"].lex, "twin_margin", None)},
              open(os.path.join(a.out, "state.json"), "w"), indent=1)
    alltexts = []
    for doc in docs:
        name = os.path.splitext(os.path.basename(doc))[0]
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))
        state.update(dir=d, calls=[], geo=[], texts=[])
        for _ in conv.convert(doc):
            pass
        state["dir"] = None
        json.dump(state["calls"], open(os.path.join(d, "calls.json"), "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(state["geo"], open(os.path.join(d, "geometry.json"), "w"))
        alltexts.extend(state["texts"])
        print(f"{name}: {len(state['calls'])} calls, {sum(c['n'] for c in state['calls'])} lines", flush=True)

    lower = {str(c): chr(c).lower() for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF and chr(c).lower() != chr(c)}
    json.dump(lower, open(os.path.join(a.out, "lower.json"), "w", encoding="utf-8"), ensure_ascii=False)

    # lexicon probes on the readings: every word, and its prefixes, against both lexicons
    lexL, lexW = rec.main.lex, rec.recs["W_wina"].lex
    probes = []
    seen = set()
    for t in alltexts:
        for w in t.split() + lexicon._words(t) + lexicon._words(t, lexicon._w_letter):
            for s in {w, w.lower(), w[:2], w[:3], w[:-1].lower(), "ΟΔΟΣ " + w, w + "Σ"}:
                if s in seen:
                    continue
                seen.add(s)
                probes.append({"s": s, "lower": s.lower(), "inL": s in lexL.set, "inLc": s in lexL.common,
                               "preL": lexL.is_prefix(s), "inW": s in lexW.set, "preW": lexW.is_prefix(s),
                               "suspL": lexL.suspicious(s), "suspW": lexW.suspicious(s),
                               "needL": lexL.line_needs(s), "needW": lexW.line_needs(s)})
    json.dump(probes, open(os.path.join(a.out, "words.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(len(probes), "word probes")

    import math
    r = np.random.default_rng(5)
    x = np.concatenate([np.exp(r.random(300000) * -30), r.random(100000), r.random(50000) * 1e-8])
    y = np.array([math.log1p(v) for v in x])
    np.savez(os.path.join(a.out, "log1p.npz"), x=x.view(np.int64), y=y.view(np.int64))


if __name__ == "__main__":
    main()
