"""Per-page all-content word F1 (score_odb.py's definition) for engine output dirs over an OmniDocBench sample.
    python odb_pages.py ODB_DIR OUTDIR [OUTDIR ...]  -> TSV: page, F1 per dir"""
import collections, json, os, re, sys, html as H
sys.path.insert(0, os.environ.get("ODB_SCORER", "odb")); import score_odb as S   # the OmniDocBench scorer (score_odb.py)
odb = sys.argv[1]; dirs = sys.argv[2:]
sample = json.load(open(f"{odb}/sample.json"))
def detag(h): return H.unescape(re.sub(r"<[^>]+>", " ", h))
names = [os.path.basename(d.rstrip("/")) for d in dirs]
print("page\t" + "\t".join(names) + "\t" + "\t".join("teds_" + n for n in names) + "\ttables")
for p in sample:
    stem = os.path.splitext(p["page_info"]["image_path"])[0]
    dets = [d for d in p["layout_dets"] if not d.get("ignore")]
    full_gt = " ".join(d.get("text", "") or detag(d.get("html", "")) or d.get("latex", "") for d in dets if d["category_type"] in S.BODY | S.EXTRA | {"table", "equation_isolated"})
    gt = collections.Counter(S.tokens(full_gt)); row = [stem]; trow = []
    gt_tabs = [d["html"] for d in dets if d["category_type"] == "table" and d.get("html")]
    for d in dirs:
        f = next((os.path.join(d, stem + e) for e in (".html", ".md", ".txt") if os.path.exists(os.path.join(d, stem + e))), None)
        if not f or not gt: row.append(""); trow.append(""); continue
        text, tabs, forms = S.pred_parts(f)
        trow.append(f"{sum(max([S.teds(g, x) for x in tabs] or [0.0]) for g in gt_tabs) / len(gt_tabs):.3f}" if gt_tabs else "")
        pr = collections.Counter(S.tokens(text + " " + " ".join(detag(x) for x in tabs) + " " + " ".join(forms)))
        i = sum((gt & pr).values()); r = i / sum(gt.values()); pp = i / max(1, sum(pr.values()))
        row.append(f"{2 * r * pp / max(1e-9, r + pp):.3f}")
    print("\t".join(row + trow + [str(len(gt_tabs))]))
