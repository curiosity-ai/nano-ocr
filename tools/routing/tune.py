"""Grid over the model-path options on the tuning half (A) of the held-out pages; prints the best with their score on B.
    python tune.py PRINTED_CONFIDENCE PRINTED_UNREAD_SHARE CHECK_TABLES(0/1)   (from the work directory)"""
import itertools, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from route_sim import *
rows = load("log/classify_myna.tsv", "eval")
A, B = split(rows, 0)
def ev(rs, **kw): return score(rs, NEW, dict(D, **kw), truth=TRUTH_NEW)
fixed = dict(PrintedConfidence=float(sys.argv[1]), PrintedUnreadShare=float(sys.argv[2]), PoorTable=sys.argv[3] == "1")
best = []
for mc, utr, dl, dc in itertools.product([0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6], [False, True], [None, 6, 8, 10, 12, 15, 20], [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]):
    if dl is None and dc != 0.7: continue
    kw = dict(fixed, ModelConfidence=mc, UnsureToReading=utr, DocPhotoLines=dl, DocPhotoConfidence=dc)
    best.append((ev(A, **kw), kw))
best.sort(key=lambda t: -t[0])
for a, kw in best[:8]: print(f"A {a:.3f}  B {ev(B, **kw):.3f}  {kw}")
print("current on A/B:", f"{ev(A):.3f} {ev(B):.3f}")
