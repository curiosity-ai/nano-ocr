"""Replays PageClassifier over `nano-ocr classify` output (probabilities and reading signals per page) with any
thresholds, and scores "pages reaching the engine of their class" under a routing table.
    python route_sim.py classify.tsv eval/"""
import collections, csv, json, os, random, sys
CLASSES = ["printed", "table", "handwritten", "photo"]

def load(tsv, ev):
    truth = {json.loads(l)["file"]: json.loads(l) for l in open(os.path.join(ev, "manifest.jsonl"))}
    out = []
    for r in csv.DictReader(open(tsv), delimiter="\t"):
        t = truth[r["file"]]
        if t["class"] == "ignore": continue
        g = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
        out.append(dict(file=r["file"], cls=t["class"], src=t["source"] if t["source"] != "rvl-cdip" else f"rvl/{t['class']}",
                        p=[g("p_printed"), g("p_table"), g("p_handwritten"), g("p_photo")], conf=g("confidence"),
                        unread=g("unread"), tables=g("tables"), lh=g("line_height"), wide=g("wide"),
                        lines=int(r["lines"]), hw=g("hw") if "hw" in r else 0.0, cat=r["category"]))
    return out

D = dict(ModelConfidence=0.4, MinLines=3, PrintedConfidence=0.85, PrintedUnreadShare=0.35, LowPrintedTo="mixed",
         UnreadShare=0.45, UnreadConfidence=0.75, HandwritingLineHeight=0.012, HandwritingWideShare=0.08, TableShare=0.25,
         HwShare=None, PoorTable=False, UnsureToReading=False, DocPhotoLines=None, DocPhotoConfidence=0.7,
         DocPhotoMaxConfidence=None)
# What NanoOCR ships (PageClassifierOptions.Default): the low-confidence check on tables too, an unsure verdict keeps a
# confident reading, and the photo split (DocumentPhoto / PrintedText).
SHIPPED = dict(D, UnsureToReading=True, PoorTable=True, DocPhotoLines=10, DocPhotoConfidence=0.7, DocPhotoMaxConfidence=0.95)

def classify(x, o=D):
    """PageClassifier.FromModel (with the model) / the reading rules (p is None)."""
    if x["p"][0] is not None:
        k = max(range(4), key=lambda i: x["p"][i]); top = x["p"][k]
        c = CLASSES[k]
        poor = x["lines"] >= o["MinLines"] and (x["conf"] < o["PrintedConfidence"] or x["unread"] >= o["PrintedUnreadShare"])
        if top < o["ModelConfidence"]:
            if o["UnsureToReading"] and c in ("printed", "table") and x["lines"] >= o["MinLines"] and not poor:
                return "printed" if c != "table" else "table"
            return "mixed"
        if c == "photo" and o["DocPhotoLines"] is not None and x["lines"] >= o["DocPhotoLines"] and x["conf"] >= o["DocPhotoConfidence"]:
            if o["DocPhotoMaxConfidence"] is not None and x["conf"] >= o["DocPhotoMaxConfidence"]: return "printed"
            return "docphoto"
        if c == "table" and o["PoorTable"] and poor: return o["LowPrintedTo"]
        if c == "printed" and x["lines"] >= o["MinLines"]:
            if o["HwShare"] is not None and x["hw"] >= o["HwShare"]: return "handwritten"
            if x["conf"] < o["PrintedConfidence"] or x["unread"] >= o["PrintedUnreadShare"]: return o["LowPrintedTo"]
        return c
    if x["lines"] < o["MinLines"]: return "mixed"
    if x["unread"] >= o["UnreadShare"] and x["conf"] < o["UnreadConfidence"]:
        return "handwritten" if x["lh"] >= o["HandwritingLineHeight"] or x["wide"] >= o["HandwritingWideShare"] else "mixed"
    if x["tables"] >= o["TableShare"]: return "table"
    if x["conf"] < o["PrintedConfidence"] or x["unread"] >= o["PrintedUnreadShare"]: return "mixed"
    return "printed"

OLD = {"printed": "nano", "table": "vlm", "handwritten": "vlm", "mixed": "vlm", "photo": "florence", "docphoto": "vlm"}
NEW = {"printed": "myna", "table": "myna", "handwritten": "paddle", "mixed": "paddle", "photo": "florence", "docphoto": "paddle"}
# The engine each eval source should reach under NEW: CORD receipts are text-dense photos (PaddleOCR-VL reads them best).
TRUTH_NEW = {"cord-test": "paddle"}
def score(rows, engine, o=D, show=False, truth=None):
    by = collections.defaultdict(list)
    for x in rows:
        pred = classify(x, o); by[x["src"]].append(((truth or {}).get(x["src"], engine[x["cls"]]), pred, x["cls"]))
    allr = [v for vs in by.values() for v in vs]
    ok = lambda a, b: a == engine[b]
    if show:
        print(f"{'set':22} {'n':>4} {'right':>6} {'engine':>6} {'mixed':>6}  predictions")
        for k in sorted(by):
            v = by[k]
            print(f"{k:22} {len(v):4} {sum(c == b for a, b, c in v) / len(v):6.2f} {sum(ok(a, b) for a, b, c in v) / len(v):6.2f} "
                  f"{sum(b == 'mixed' for a, b, c in v) / len(v):6.2f}  {dict(collections.Counter(b for a, b, c in v))}")
        print(f"overall right {sum(c == b for a, b, c in allr) / len(allr):.3f}, engine {sum(ok(a, b) for a, b, c in allr) / len(allr):.3f}, "
              f"mixed {sum(b == 'mixed' for a, b, c in allr) / len(allr):.3f}, n={len(allr)}")
    return sum(ok(a, b) for a, b, c in allr) / len(allr)

def split(rows, seed=0):
    """Stratified halves by source: tune on one, report on the other."""
    by = collections.defaultdict(list)
    for x in sorted(rows, key=lambda x: x["file"]): by[x["src"]].append(x)
    a, b = [], []
    for k, v in by.items():
        random.Random(seed).shuffle(v); a += v[: len(v) // 2]; b += v[len(v) // 2:]
    return a, b

if __name__ == "__main__":
    rows = load(sys.argv[1], sys.argv[2])
    print("== old routing (PicoOCR era), current thresholds"); score(rows, OLD, show=True)
    print("== new routing, PicoOCR's checks"); score(rows, NEW, show=True, truth=TRUTH_NEW)
    print("== new routing, recalibrated (SHIPPED)"); score(rows, NEW, SHIPPED, show=True, truth=TRUTH_NEW)
    A, B = split(rows)
    print(f"held-out half B: PicoOCR's checks {score(B, NEW, truth=TRUTH_NEW):.3f}, recalibrated {score(B, NEW, SHIPPED, truth=TRUTH_NEW):.3f}")
