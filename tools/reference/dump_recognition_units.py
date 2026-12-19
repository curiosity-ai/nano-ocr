"""Unit fixtures for RecognitionTests (tests/fixtures/recognition/units/): the rescoring passes run on onnxruntime's
recorded recognizer outputs (tests/fixtures/trace, trace_models.py), as they are and with misreads injected, so the
lexicon search, the CJK character LM and the Hangul repair are exercised far beyond what the corpus pages trigger.

  lexfix.npz / lexfix.json   Lexicon.fix: per case the line's blank / topv / topi (n frames), the lexicon ("L", "H" or
                             "W"), Python's labels and `changed`
  clm.json                   CharLM.fix + Repair.fix on greedy emissions (inputs referenced into clm.npz)
  text.json                  _lex_harm, fix_line, fix_page_cedilla, _homoglyph, to_logical, from_classes_aligned,
                             to_visual on corpus readings and crafted strings

Misreads: in a random subset of frames whose top class is a letter, the first and second classes swap (the scores
stay sorted, so the frame now reads the runner-up), which turns lexicon words into the 1-2 letter misreads the
rescoring exists for.

  python tools/reference/dump_recognition_units.py [--models DIR] [--trace DIR] [--out DIR]
"""
import argparse
import json
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models"))
    ap.add_argument("--trace", default=os.path.join(DOTNET, "tests", "fixtures", "trace"))
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "recognition", "units"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from myna_ocr import labels, route, scriptfix
    rr = route.RoutedRecognizer(a.models, 1)
    by_model = {"rec_topk.onnx": "L", "rec_topk_H.onnx": "H", "rec_topk_W_wina.onnx": "W_wina", "rec_topk_W_winb.onnx": "W_winb",
                "rec_topk_W_woth.onnx": "W_woth", "rec_topk_W_wsea.onnx": "W_wsea"}
    rng = random.Random(7)
    arrays, cases, ccases, carrays = {}, [], [], {}
    texts = []
    for doc in sorted(os.listdir(a.trace)):
        idx = json.load(open(os.path.join(a.trace, doc, "index.json")))
        for e in idx:
            m = e["model"]
            if not (m in by_model or m in ("rec_topk_C.onnx", "rec_topk_C_k.onnx")):
                continue
            z = np.load(os.path.join(a.trace, doc, e["file"]))
            ids, conf, lengths = z["out.ids"], z["out.conf"], z["out.lengths"]
            blank, topv, topi = z["out.blank"], z["out.topv"], z["out.topi"]
            T = ids.shape[1]
            for b in range(ids.shape[0]):
                n = int(min(lengths[b], T))
                for variant in range(4 if m in by_model else 12):
                    tv, ti = topv[b].copy(), topi[b].copy()
                    if variant:
                        rec = rr.recs["C" if m == "rec_topk_C.onnx" else "C_k" if m == "rec_topk_C_k.onnx" else by_model[m]]
                        lt = [t for t in range(n) if 0 < ti[t, 0] <= len(rec.chars) and ti[t, 1] > 0
                              and rec.chars[ti[t, 0] - 1].isalpha()]
                        if not lt:
                            continue
                        for t in rng.sample(lt, min(len(lt), rng.choice([1, 1, 2, 3]))):
                            ti[t, 0], ti[t, 1] = ti[t, 1], ti[t, 0]
                    k = len(cases) if m in by_model else len(ccases)
                    if m in by_model:
                        lex = rr.recs[by_model[m]].lex
                        labs, changed = lex.fix(blank[b], tv, ti, n)
                        arrays[f"blank.{k}"] = blank[b].astype(np.float32)
                        arrays[f"topv.{k}"] = tv.astype(np.float32)
                        arrays[f"topi.{k}"] = ti.astype(np.int64)
                        cases.append({"lex": by_model[m], "model": m, "n": n, "labels": [[int(c), int(t)] for c, t in labs],
                                      "changed": bool(changed)})
                    else:
                        rec = rr.recs["C" if m == "rec_topk_C.onnx" else "C_k"]
                        seq, cs, xs, fr = [], [], [], []
                        prev = -1
                        idl = ti[:, 0]   # the injected misreads change the greedy reading too
                        fw = 8.0
                        for t in range(n):
                            kk = int(idl[t])
                            if kk != prev and kk != 0:
                                seq.append(rec.chars[kk - 1] if 0 < kk <= len(rec.chars) else "")
                                cs.append(float(conf[b, t]) if not variant else 0.9 * float(np.exp(tv[t, 0])))
                                xs.append((t + 0.5) * fw); fr.append(t)
                            prev = kk
                        s1, ch = rec.clm.fix(seq, cs, fr, tv, ti)
                        s2, cs2, xs2, fr2 = rec.hg.fix(s1, cs, xs, fr, tv, ti)
                        text, txs = labels.from_classes_aligned(s2, xs2)
                        carrays[f"topv.{k}"] = tv.astype(np.float32)
                        carrays[f"topi.{k}"] = ti.astype(np.int64)
                        ccases.append({"model": m, "seq": seq, "cs": cs, "xs": xs, "fr": fr, "clm": s1, "changed": bool(ch),
                                       "hg": [s2, cs2, xs2, fr2], "text": text, "txs": txs})
    np.savez_compressed(os.path.join(a.out, "lexfix.npz"), **arrays)
    json.dump(cases, open(os.path.join(a.out, "lexfix.json"), "w", encoding="utf-8"), ensure_ascii=False)
    np.savez_compressed(os.path.join(a.out, "clm.npz"), **carrays)
    json.dump(ccases, open(os.path.join(a.out, "clm.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(len(cases), "lexicon cases,", sum(c["changed"] for c in cases), "changed;", len(ccases), "C cases,",
          sum(c["changed"] for c in ccases), "LM changes,", sum(c["hg"][0] != c["clm"] for c in ccases), "Hangul repairs")

    # text functions: corpus readings (recognition/<doc>/calls.json) and crafted strings
    rdir = os.path.join(os.path.dirname(a.out))
    for doc in sorted(os.listdir(rdir)):
        f = os.path.join(rdir, doc, "calls.json")
        if os.path.exists(f):
            for c in json.load(open(f, encoding="utf-8")):
                texts.extend(t for t, _, _ in c["out"])
                texts.extend(v[0] for v in c["alt"].values())
    texts += ["2o19 and 1O0 l99 3l4 2019. (2o19) 2oo9 CO2 H2O 30oC 1I23,", "UпіLаb XPHMATΙΣΤ А2А P/p Ἡ ἡ ἤ ὁ λόγος καὶ",
              "Ἡ πόλη είναι μεγάλη και όμορφη", "Şcoala ţară Ţara şi ș", "țară și ş", "Style (c) 10mm 92835 forty-two and/or",
              "Styte O 1Omm S2835 forty-twa and/ar", "ПРИВЕТ мир Hello ΑΒΓ", "naïve café", "x" * 3]
    vocab = rr.main.lex.set
    tout = []
    for i, t in enumerate(texts):
        u = texts[(i * 7 + 3) % len(texts)]
        tout.append({"t": t, "u": u, "harm": route._lex_harm(t, u, vocab), "harm_self": route._lex_harm(t, t, vocab),
                     "fix_line": scriptfix.fix_line(t), "homoglyph": route._homoglyph(t)})
    pages = [texts[i:i + 9] for i in range(0, len(texts), 9)] + [["Şcoala ţară ş", "ș"], ["ș ț", "ş ţ ș ț", "Ș"], ["şţŞ", "ș"]]
    cedilla = [{"in": p, "out": scriptfix.fix_page_cedilla(p)} for p in pages]
    # Indic visual order: every W-expert reading through to_visual and back
    vis = []
    for t in texts:
        v = labels.to_visual(t)
        ch = list(v)
        xs = [float(i) * 1.5 for i in range(len(ch))]
        lc, lx = labels.to_logical(ch, xs)
        fc, fx = labels.from_classes_aligned(lc, lx)
        vis.append({"t": t, "visual": v, "logical": [lc, lx], "aligned": [fc, fx]})
    json.dump({"texts": tout, "cedilla": cedilla, "visual": vis}, open(os.path.join(a.out, "text.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print(len(tout), "texts")


if __name__ == "__main__":
    main()
