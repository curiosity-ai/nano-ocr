"""Re-render cached runs (run_pages.py's cache_<tag>/*.pkl) with other matching options, without re-running Myna.

    python rerender.py CACHE_DIR OUT_DIR --units piece [--keep-empty]
"""
import argparse, glob, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import myna_slanet as MS
ap = argparse.ArgumentParser()
ap.add_argument("cache"); ap.add_argument("out")
ap.add_argument("--units", default="piece")
ap.add_argument("--keep-empty", action="store_true")
ap.add_argument("--matcher", default="paddlex")
ap.add_argument("--gate", nargs="?", const=True, default=False, help="apply use_slanet; --gate trunc also rejects truncated structures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(a.cache, "*.pkl"))):
    pages, stash = pickle.load(open(f, "rb"))
    hs = [MS.render(p, stash, a.units, not a.keep_empty, a.matcher, a.gate)[0] for p in pages]
    open(os.path.join(a.out, os.path.basename(f)[:-4] + ".html"), "w", encoding="utf-8").write("\n".join(hs))
