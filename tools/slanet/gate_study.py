"""Per table block of cached runs: Myna's and SLANet's TEDS against the page's best-matching annotated table, with the
features a gate could use.  python gate_study.py CACHE_DIR [--odb DIR]"""
import argparse, glob, json, os, pickle, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import myna_slanet as MS, slanet as SL
ap = argparse.ArgumentParser(); ap.add_argument("cache"); ap.add_argument("--odb", default="/home/user/omnidoc")
a = ap.parse_args()
sys.path.insert(0, a.odb); import score_odb as S
gt = {os.path.splitext(p["page_info"]["image_path"])[0]: [d["html"] for d in p["layout_dets"] if d["category_type"] == "table" and d.get("html") and not d.get("ignore")]
      for p in json.load(open(os.path.join(a.odb, "sample.json")))}

def shape(h):
    rows = re.findall(r"<tr>(.*?)</tr>", h, re.S)
    cells = [re.findall(r"<t[dh]([^>]*)>(.*?)</t[dh]>", r, re.S) for r in rows]
    ncol = max([sum(int((re.findall(r'colspan="(\d+)"', at) or [1])[0]) for at, _ in r) for r in cells] or [0])
    allc = [c for r in cells for c in r]
    return len(rows), ncol, sum(1 for _, t in allc if not re.sub(r"<[^>]+>", "", t).strip()) / max(1, len(allc))

print(f"{'page':34} {'myna':>6} {'slan':>6}  myna r/c/empty   slan r/c/empty  score  px/line  units")
for f in sorted(glob.glob(os.path.join(a.cache, "*.pkl"))):
    stem = os.path.basename(f)[:-4]
    pages, stash = pickle.load(open(f, "rb"))
    for p in pages:
        for bl in p.blocks:
            if bl.label != "table" or not bl.html:
                continue
            st = stash.get(tuple(sorted(bl.segs)))
            if st is None:
                continue
            toks, boxes, sc, ms = st
            us = MS.units(p.segs, bl.segs, "piece")
            m = SL.match_aligned(toks, [list(map(float, b)) for b in boxes], [list(map(float, u[0])) for u in us])
            for k in m:
                m[k] = SL.reading_order([us[j][0] for j in m[k]], m[k])
            sh = SL.drop_empty_rows(SL.html(toks, m, [MS.unit_text(p.segs, u) for u in us]))
            g = gt.get(stem, [])
            tm = max([S.teds(x, bl.html) for x in g] or [0]); ts = max([S.teds(x, sh) for x in g] or [0])
            lh = float(np.median([p.segs[i].box[3] - p.segs[i].box[1] for i in bl.segs]))
            W, H = float(bl.box[2] - bl.box[0]), float(bl.box[3] - bl.box[1])
            pxl = lh * 488 / max(W, H)
            r1, c1, e1 = shape(bl.html); r2, c2, e2 = shape(sh)
            print(f"{stem[:34]:34} {tm:6.3f} {ts:6.3f}  {r1:3d}/{c1:2d}/{e1:4.2f}     {r2:3d}/{c2:2d}/{e2:4.2f}    {sc:5.3f}  {pxl:5.1f}  {len(us):4d}")
