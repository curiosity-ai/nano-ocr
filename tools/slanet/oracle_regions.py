"""Ceiling study: SLANet_plus on the ANNOTATED table regions (not Myna's), filled with Myna's own OCR units (cached
pages, run_pages.py) by the aligned matcher.  Separates "region" errors from "structure / text" errors.
    python oracle_regions.py CACHE_DIR [--odb DIR]"""
import argparse, json, os, pickle, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import myna_slanet as MS, slanet as SL
ap = argparse.ArgumentParser(); ap.add_argument("cache"); ap.add_argument("--odb", default="/home/user/omnidoc")
a = ap.parse_args()
sys.path.insert(0, a.odb); import score_odb as S
net = SL.SLANet("ort", 4)
res = []
for p in json.load(open(os.path.join(a.odb, "sample.json"))):
    stem = os.path.splitext(p["page_info"]["image_path"])[0]
    f = os.path.join(a.cache, stem + ".pkl")
    if not os.path.exists(f):
        continue
    pages, _ = pickle.load(open(f, "rb"))
    pg = pages[0]
    img = cv2.imread(os.path.join(a.odb, "images", p["page_info"]["image_path"]), cv2.IMREAD_GRAYSCALE)
    if (pg.width, pg.height) != (img.shape[1], img.shape[0]) or pg.rotation:
        print("skip (frame differs)", stem); continue
    sb = np.array([s.box[:4] for s in pg.segs], np.float32).reshape(-1, 4)
    for d in p["layout_dets"]:
        if d["category_type"] != "table" or d.get("ignore") or not d.get("html"):
            continue
        q = d["poly"]; x0, y0, x1, y1 = int(min(q[0::2])), int(min(q[1::2])), int(max(q[0::2])) + 1, int(max(q[1::2])) + 1
        cx, cy = (sb[:, 0] + sb[:, 2]) / 2, (sb[:, 1] + sb[:, 3]) / 2
        ids = [i for i in range(len(pg.segs)) if x0 <= cx[i] <= x1 and y0 <= cy[i] <= y1]
        toks, boxes, sc = net(img[y0:y1, x0:x1])
        boxes = boxes + np.array([x0, y0, x0, y0], np.float32)
        us = MS.units(pg.segs, ids, "piece")
        m = SL.match_aligned(toks, [list(map(float, b)) for b in boxes], [list(map(float, u[0])) for u in us]) if us else {}
        for k in m:
            m[k] = SL.reading_order([us[j][0] for j in m[k]], m[k])
        h = SL.drop_empty_rows(SL.html(toks, m, [MS.unit_text(pg.segs, u) for u in us]))
        t = S.teds(d["html"], h)
        tst = S.teds(*(__import__("re").sub(r"(<t[dh][^>]*>).*?(</t[dh]>)", r"\1\2", x, flags=__import__("re").S) for x in (d["html"], h)))
        res.append((stem, t, tst, len(toks)))
        print(f"{stem[:40]:40} TEDS {t:.3f}  TEDS-S {tst:.3f}  tokens {len(toks)}")
print(f"mean over {len(res)}: TEDS {np.mean([r[1] for r in res]):.3f}  TEDS-S {np.mean([r[2] for r in res]):.3f}")
