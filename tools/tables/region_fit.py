"""The cost/quality curve when PaddleOCR-VL re-reads only the risky tables' regions (crops), not their pages.

A table whose risk reaches t is re-read from its crop (region_rows.py: the annotated tables it holds take the crop's
TEDS, the cost is the crop's seconds); a page whose missed-table risk reaches t is re-read whole (page TEDS and seconds,
and its tables need no crop). Risks are leave-one-page-out (or train -> test), from the shipped two-stage model.
Shares are of the page policy's "every candidate page" (the same denominators as fit.py).

usage: python region_fit.py regions.tsv rows_*.tsv [--train odb51,odbt --test heldout]"""
import argparse, collections, csv
from fit import load, two_stage, Model, cv_predict, ROUTED

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("regions"); ap.add_argument("rows", nargs="+")
    ap.add_argument("--train", default=""); ap.add_argument("--test", default="")
    a = ap.parse_args()
    reg = {(r["set"], r["stem"], r["idx"]): r for r in csv.DictReader(open(a.regions, encoding="utf-8"), delimiter="\t")}
    R = load(a.rows); T = [r for r in R if r["kind"] == "table"]
    trs = a.train.split(",") if a.train else None
    tri = [i for i, r in enumerate(T) if r["set"] in trs] if trs else None
    rv, _ = two_stage(T, ["t_area", "t_multirow"], ["t_final_empty", "t_final_spans"], train=tri)
    risk = {(r["set"], r["stem"], r["idx"]): v for r, v in zip(T, rv)}
    PR = [r for r in R if r["kind"] == "page" and float(r["p_tables"]) == 0]
    ms = ["p_uncovered_grid_share", "p_tab_lines_out_share", "p_type_table"]
    yp = [int(float(r["gain"]) > 0.1) for r in PR]
    if trs:
        tr = [i for i, r in enumerate(PR) if r["set"] in trs]
        pv = Model(ms).fit([PR[i] for i in tr], [yp[i] for i in tr]).predict(PR)
    else:
        pv = cv_predict(PR, yp, ms)
    prisk = collections.defaultdict(float, {(r["set"], r["stem"]): v for r, v in zip(PR, pv)})
    if trs: R = [r for r in R if r["set"] in a.test.split(",")]
    pages = collections.OrderedDict()
    for r in R:
        if r["category"] in ROUTED: continue
        pg = pages.setdefault((r["set"], r["stem"]), dict(s=float(r["paddle_s"]), my=0.0, pa=0.0, tabs=[], miss=prisk[(r["set"], r["stem"])]))
        pg["my"] += float(r["myna_teds"]); pg["pa"] += float(r["paddle_teds"])
        if r["kind"] == "table":
            k = (r["set"], r["stem"], r["idx"]); g = reg.get(k)
            pg["tabs"].append(dict(risk=risk[k], my=float(r["myna_teds"]), crop=float(g["crop_teds"]) if g else float(r["myna_teds"]),
                                   s=float(g["crop_s"]) if g else 0.0, missing=g is None))
    base = sum(float(r["paddle_teds"]) for r in R if r["category"] in ROUTED)
    N = sum(int(r["n_gt"]) for r in R)
    P = list(pages.values())
    missing = sum(t["missing"] for p in P for t in p["tabs"])
    def at(t, page_t):
        teds, sec, regions, whole = base, 0.0, 0, 0
        for p in P:
            if p["miss"] >= page_t:
                teds += p["pa"]; sec += p["s"]; whole += 1; continue
            teds += p["my"]
            for x in p["tabs"]:
                if x["risk"] >= t: teds += x["crop"] - x["my"]; sec += x["s"]; regions += 1
        return teds / N, sec, regions, whole
    never = at(2, 2)[0]; allp = (base + sum(p["pa"] for p in P)) / N; allsec = sum(p["s"] for p in P)
    ntab = sum(len(p["tabs"]) for p in P)
    print(f"{len(P)} candidate pages, {ntab} Myna tables ({missing} without a crop reading), {N} annotated tables; never {never:.3f}, "
          f"every page re-read {allp:.3f} at {allsec / len(P):.1f} s/page")
    def row(name, v):
        teds, sec, regions, whole = v
        print(f"| {name} | {regions} ({regions / max(ntab, 1):.0%}) | {whole} | {sec / len(P):.1f} ({sec / allsec:.0%}) | {teds:.3f} | {(teds - never) / (allp - never):.0%} |")
    print("| policy | regions re-read | pages re-read | PaddleOCR-VL s/page (share) | TEDS | recovered |")
    print("| --- | --- | --- | --- | --- | --- |")
    row("every Myna table's region", at(-1, 2)); row("every Myna table's region, missed-table pages whole (risk ≥ 0.6)", at(-1, 0.6))
    for t in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3): row(f"risk ≥ {t}", at(t, t))

if __name__ == "__main__":
    main()
