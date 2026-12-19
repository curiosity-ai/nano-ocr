"""Sweeps the low-confidence check over the pages with ground truth (policy.py): word F1 and seconds per page per set."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import *
from route_sim import classify, D
ENG={"printed":"myna","table":"myna","handwritten":"paddle","mixed":"paddle","photo":"florence","docphoto":"paddle"}
def mk(**kw):
    o=dict(D,**kw); return lambda x: ENG[classify(x,o)]
G=[g for g in GROUPS if g!="odbt" or len(sys.argv)>1]
base=dict(UnsureToReading=True,DocPhotoLines=10,DocPhotoConfidence=0.7)
print(f"{'rule':26}" + "".join(f"{g:>16}" for g in G))
def line(lbl, pol):
    o=run(pol,lbl,show=False,groups=G)
    print(f"{lbl:26}" + "".join(f"{o[g][0]:8.3f}{o[g][1]:7.1f}s" for g in G))
line("all myna", lambda x:"myna"); line("all paddle", lambda x:"paddle")
line("current (nano thresholds)", mk())
for pc in (0.0,0.75,0.8,0.85,0.88,0.9):
    for pt in (False,True):
        for us in (0.35,1.1):
            line(f"poor<{pc} u{us} tab={int(pt)}", mk(PrintedConfidence=pc,PrintedUnreadShare=us if pc>0 else 1.1,PoorTable=pt,**base))
