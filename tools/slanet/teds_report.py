"""Per-table TEDS of output folders against OmniDocBench annotations, with the scorer's own TEDS / table extraction
(score_odb.py, from ODB_DIR).  Each annotated table scores its best-matching predicted table (0 if none).

    python teds_report.py [--odb /home/user/omnidoc] DIR [DIR ...]
"""
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--odb", default="/home/user/omnidoc")
ap.add_argument("--struct", action="store_true", help="also TEDS-S (structure only: cell text ignored)")
a = ap.parse_args()
sys.path.insert(0, a.odb)
import score_odb as S
import re

def strip_text(h):
    return re.sub(r"(<t[dh][^>]*>).*?(</t[dh]>)", r"\1\2", h, flags=re.S)

sample = json.load(open(os.path.join(a.odb, "sample.json")))
rows = []
for p in sample:
    stem = os.path.splitext(p["page_info"]["image_path"])[0]
    gts = [d["html"] for d in p["layout_dets"] if d["category_type"] == "table" and d.get("html") and not d.get("ignore")]
    for k, g in enumerate(gts):
        r = [stem[:38] + (f"#{k}" if len(gts) > 1 else "")]
        for d in a.dirs:
            f = next((os.path.join(d, stem + e) for e in (".html", ".md") if os.path.exists(os.path.join(d, stem + e))), "")
            tabs = S.pred_parts(f)[1] if os.path.exists(f) else []
            r.append((max([S.teds(g, x) for x in tabs] or [0.0]), len(tabs)))
            if a.struct:
                r.append((max([S.teds(strip_text(g), strip_text(x)) for x in tabs] or [0.0]), len(tabs)))
        rows.append(r)
names = []
for d in a.dirs:
    names.append(os.path.basename(d.rstrip("/"))[:18])
    if a.struct:
        names.append("  (struct)")
print(f"{'table':42}" + "".join(f"{n:>20}" for n in names))
for r in rows:
    print(f"{r[0]:42}" + "".join(f"{v:>14.3f} ({n:>2})" for v, n in r[1:]))
print(f"{'mean (' + str(len(rows)) + ')':42}" + "".join(f"{sum(r[i][0] for r in rows) / len(rows):>20.3f}" for i in range(1, len(rows[0]))))
