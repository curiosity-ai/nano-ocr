"""Held-out OmniDocBench pages for validating the SLANet prototype: pages with annotated tables that are NOT in the
51-page sample, stratified by data_source (quota per source) and, within a source, round-robin over language
(random.seed(7)).  Writes OUT/sample.json (the scorer's format), downloads the images into OUT/images/ and writes
OUT/score_odb.py (the sample scorer pointed at OUT).  OmniDocBench is research-only: keep OUT local, never commit it.

    python select_heldout.py /home/user/omnidoc /home/user/omnidoc_heldout
"""
import collections, json, os, random, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

odb, out = sys.argv[1], sys.argv[2]
QUOTA = {"research_report": 5, "academic_literature": 5, "book": 5, "exam_paper": 5, "PPT2PDF": 4,
         "colorful_textbook": 4, "note": 4, "newspaper": 4, "magazine": 4}
full = json.load(open(os.path.join(odb, "OmniDocBench.json")))
seen = {p["page_info"]["image_path"] for p in json.load(open(os.path.join(odb, "sample.json")))}
cand = [p for p in full if p["page_info"]["image_path"] not in seen and
        any(d["category_type"] == "table" and d.get("html") and not d.get("ignore") for d in p["layout_dets"])]
random.seed(7)
by = collections.defaultdict(lambda: collections.defaultdict(list))
for p in cand:
    by[p["page_info"]["page_attribute"]["data_source"]][p["page_info"]["page_attribute"]["language"]].append(p)
pick = []
for ds, q in QUOTA.items():
    langs = {l: random.sample(v, len(v)) for l, v in by[ds].items()}
    got = 0
    while got < q and any(langs.values()):
        for l in sorted(langs):
            if langs[l] and got < q:
                pick.append(langs[l].pop()); got += 1
os.makedirs(os.path.join(out, "images"), exist_ok=True)
json.dump(pick, open(os.path.join(out, "sample.json"), "w"), ensure_ascii=False)
src = open(os.path.join(odb, "score_odb.py"), encoding="utf-8").read().replace(f'ODB = "{odb}"', f'ODB = "{out}"')
open(os.path.join(out, "score_odb.py"), "w", encoding="utf-8").write(src)

def get(p):
    n = p["page_info"]["image_path"]; dst = os.path.join(out, "images", n)
    if not os.path.exists(dst):
        u = "https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/main/images/" + urllib.parse.quote(n)
        with urllib.request.urlopen(u, timeout=60) as r:
            open(dst, "wb").write(r.read())
with ThreadPoolExecutor(6) as ex:
    list(ex.map(get, pick))
print(len(pick), "pages,", sum(sum(1 for d in p["layout_dets"] if d["category_type"] == "table" and d.get("html") and not d.get("ignore")) for p in pick), "tables")
