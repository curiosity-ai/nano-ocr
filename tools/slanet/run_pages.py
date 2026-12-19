"""Run Myna (Python) with the SLANet hook over images / PDFs; write OUT/<variant>/<stem>.html for Myna as-is and for
each OCR-unit mode, plus OUT/<tag>.timings.json.

    python run_pages.py --out DIR [--merge none|stack|near] [--pad 0.5] [--threads 4] [--sl-threads 1] FILES...
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from myna_ocr import pipeline as P
import myna_slanet as MS

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--models", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "NanoOcr.Models", "Models"))
ap.add_argument("--merge", default="none")
ap.add_argument("--pad", type=float, default=0.5)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--sl-threads", type=int, default=1)
ap.add_argument("--units", default="seg,piece,word")
ap.add_argument("--guard", type=int, default=0, help="grid merge kept only when the merged block reads as >= N columns (0: off)")
ap.add_argument("--keep-empty", action="store_true")
a = ap.parse_args()
conv = P.Converter(a.models, threads=a.threads)
hook = MS.Hook(conv, merge=a.merge, pad=a.pad, threads=a.sl_threads, guard=a.guard)
tag = f"{a.merge}_p{a.pad:g}" + (f"_g{a.guard}" if a.guard else "")
modes = a.units.split(",")
dirs = {"myna": os.path.join(a.out, f"myna_{tag}")} | {m: os.path.join(a.out, f"sl_{tag}_{m}") for m in modes}
for d in dirs.values():
    os.makedirs(d, exist_ok=True)
tim = []
for f in a.files:
    stem = os.path.splitext(os.path.basename(f))[0]
    hook.stash.clear(); hook.ms.clear()
    t = time.perf_counter()
    pages = [p for _, p in conv.convert(f)]
    page_ms = 1000 * (time.perf_counter() - t)
    sl_ms = sum(x[0] for x in hook.ms)
    tim.append({"file": stem, "page_ms": page_ms, "slanet_ms": [x[0] for x in hook.ms], "crops": [list(x[1]) for x in hook.ms],
                "tokens": [x[2] for x in hook.ms], "tables": len(hook.ms)})
    open(os.path.join(dirs["myna"], stem + ".html"), "w", encoding="utf-8").write("\n".join(p.html for p in pages))
    import pickle
    os.makedirs(os.path.join(a.out, "cache_" + tag), exist_ok=True)
    for p in pages:
        p.shrike_raw = None
    pickle.dump((pages, dict(hook.stash)), open(os.path.join(a.out, "cache_" + tag, stem + ".pkl"), "wb"))
    nrep = []
    for m in modes:
        rs = [MS.render(p, hook.stash, m, not a.keep_empty) for p in pages]
        hs = [r[0] for r in rs]
        nrep = [r[1] for r in rs]
        open(os.path.join(dirs[m], stem + ".html"), "w", encoding="utf-8").write("\n".join(hs))
    print(f"{stem[:60]:60} page {page_ms:7.0f} ms (incl. slanet {sl_ms:6.0f} ms over {len(hook.ms)} tables, replaced {nrep})", flush=True)
json.dump(tim, open(os.path.join(a.out, f"{tag}.timings.json"), "w"), indent=1)
