"""End-to-end value of a routing policy on the pages with text truth: every page is read by Myna (and classified), then
handed to the engine the policy picks; reports word F1 and seconds per page (Myna's time + the routed engine's).
Data: log/sets_pages.tsv (score_sets.py), log/odb_pages_*.tsv (odb_pages.py), classify TSVs, timings."""
import csv, collections, os, re, sys
R = os.environ.get("ROUTING_WORK", "work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from route_sim import CLASSES

def sig(r):
    g = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
    return dict(p=[g("p_printed"), g("p_table"), g("p_handwritten"), g("p_photo")], conf=g("confidence"), unread=g("unread"),
                tables=g("tables"), lh=g("line_height"), wide=g("wide"), lines=int(r["lines"]), hw=g("hw") or 0.0, cat=r["category"], tc=int(r["table_count"]))

def stem(f): return os.path.splitext(os.path.basename(f))[0]
pages = {}   # (group, page) -> dict(signals, f1{engine}, t{engine})
def add(group, page, s): pages[(group, page)] = dict(s, f1={}, t={}, group=group)

for r in csv.DictReader(open(f"{R}/log/classify_sets.tsv"), delimiter="\t"):
    st = r["file"].split("/")[-2]
    if st in ("iam_pages", "cord", "totaltext", "funsd", "printed"): add(st, stem(r["file"]), sig(r))
for fn, grp in (("classify_odb.tsv", "odb51"), ("classify_odbt.tsv", "odbt")):
    for r in csv.DictReader(open(f"{R}/log/{fn}"), delimiter="\t"):
        if grp == "odb51" and "omnidoc_heldout" in r["file"]: continue
        add(grp, stem(r["file"]), sig(r))
for r in csv.DictReader(open(f"{R}/log/sets_pages.tsv"), delimiter="\t"):
    if (r["set"], r["page"]) in pages: pages[r["set"], r["page"]]["f1"][r["engine"]] = float(r["f1"])
for grp in ("odb51", "odbt"):
    f = f"{R}/log/odb_pages_{grp}.tsv"
    if not os.path.exists(f): continue
    for r in csv.DictReader(open(f), delimiter="\t"):
        k = (grp, r["page"])
        if k in pages:
            for e in ("myna", "paddle", "florence", "nano", "myna_slanet", "myna_py"):
                if r.get(e): pages[k]["f1"][e] = float(r[e])
                if r.get("teds_" + e): pages[k].setdefault("teds", {})[e] = float(r["teds_" + e])
            if "myna" not in pages[k]["f1"] and "myna_py" in pages[k]["f1"]: pages[k]["f1"]["myna"] = pages[k]["f1"]["myna_py"]
# times
def bench(path, grp):
    if not os.path.exists(path): return
    for l in open(path):
        p = l.rstrip("\n").split("\t")
        if len(p) == 2 and re.search(r"\.(png|jpg)$", p[0]) and (grp, stem(p[0])) in pages: pages[grp, stem(p[0])]["t"]["myna"] = float(p[1]) / 1000
for g in ("iam_pages", "cord", "totaltext", "funsd", "printed", "odbt"): bench(f"{R}/log/myna_bench_{g}.tsv", g)
bench(f"{R}/log/myna_bench_odb51_all.tsv", "odb51")
def logt(path, grp, eng):
    if not os.path.exists(path): return
    for m in re.finditer(r"(\S[^\n]*?): \d+ blocks? in ([\d.]+)s", open(path, errors="ignore").read()):
        name = m.group(1).split("      ")[-1].strip()
        if (grp, name) in pages: pages[grp, name]["t"][eng] = float(m.group(2))
for g in ("iam_pages", "cord", "totaltext", "funsd", "odbt"): logt(f"{R}/log/paddle_{g}.log", g, "paddle")
logt(f"{R}/log/paddle_printed.log", "printed", "paddle"); logt(f"{R}/log/paddle_odb51.log", "odb51", "paddle")
for g in ("iam_pages", "cord", "totaltext", "funsd", "printed", "odb51", "odbt"):
    for f in (f"{R}/log/florence_{g}.tsv",):
        if os.path.exists(f):
            for l in open(f):
                p = l.rstrip("\n").split("\t")
                if len(p) == 2 and (g, p[0]) in pages: pages[g, p[0]]["t"]["florence"] = float(p[1])

GROUPS = ["printed", "odb51", "funsd", "odbt", "iam_pages", "cord", "totaltext"]
def run(policy, label, show=True, groups=GROUPS):
    tot = collections.defaultdict(list); out = {}
    for g in groups:
        f1s, ts, eng, teds = [], [], collections.Counter(), []
        for (gg, _), x in pages.items():
            if gg != g: continue
            e = policy(x); eng[e] += 1
            f = x["f1"].get(e, x["f1"].get("myna_py") if e == "myna" else None)
            if f is None: f = x["f1"].get("myna", 0.0) if e == "florence" else None
            if f is None: continue
            if x.get("teds"): teds.append(x["teds"].get(e, x["teds"].get("myna_slanet" if e == "myna" else e, 0.0)))
            f1s.append(f); ts.append(x["t"].get("myna", 0.5) + (x["t"].get(e, 0) if e != "myna" else 0))
        out[g] = (sum(f1s) / max(1, len(f1s)), sum(ts) / max(1, len(ts)), len(f1s), dict(eng), sum(teds) / len(teds) if teds else None)
    if show:
        print(f"{label:28}" + "".join(f"{g:>10}" for g in groups) + "      mean")
        print(f"{'  F1':28}" + "".join(f"{out[g][0]:10.3f}" for g in groups) + f"{sum(out[g][0] for g in groups) / len(groups):10.3f}")
        print(f"{'  s/page':28}" + "".join(f"{out[g][1]:10.1f}" for g in groups) + f"{sum(out[g][1] for g in groups) / len(groups):10.1f}")
        print(f"{'  routed':28}" + "  ".join(f"{g}:{out[g][3]}" for g in groups))
    return out
