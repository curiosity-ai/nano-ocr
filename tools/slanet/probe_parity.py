"""Parity of SLANet_plus on NanoOcr's C# ONNX interpreter (SlanetProbe, split graphs) against onnxruntime on the single
fixed graph and against Paddle Inference on the original model: same tokens, same boxes (within tolerance).

    python probe_parity.py PROBE_DLL SPLIT_DIR FIXED.onnx IMAGE[:x0,y0,x1,y1] ...
"""
import os, subprocess, sys, tempfile
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slanet as SL

dll, split, fixed = sys.argv[1:4]
ort = SL.SLANet("ort", 1, fixed)
pd = SL.SLANet("paddle", 1)
tmp = tempfile.mkdtemp()
for spec in sys.argv[4:]:
    path, _, box = spec.partition(":")
    img = cv2.imread(path)
    if box:
        x0, y0, x1, y1 = map(int, box.split(","))
        img = img[y0:y1, x0:x1]
    x, ori = SL.preprocess(img)
    x.astype("<f4").tofile(os.path.join(tmp, "x.bin"))
    out = subprocess.run(["/root/.dotnet/dotnet", dll, split, os.path.join(tmp, "x.bin"), os.path.join(tmp, "cs"), "3"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    la, pa = ort.raw(x)
    lp, pp = pd.raw(x)
    T = la.shape[1]
    lc = np.fromfile(os.path.join(tmp, "cs.loc.bin"), "<f4")
    pc = np.fromfile(os.path.join(tmp, "cs.probs.bin"), "<f4")
    ok = lc.size == la.size and pc.size == pa.size
    lc, pc = (lc.reshape(la.shape), pc.reshape(pa.shape)) if ok else (lc, pc)
    tc = SL.decode(lc, pc, ori) if ok else None
    to, tp = SL.decode(la, pa, ori), SL.decode(lp, pp, ori)
    print(f"{os.path.basename(path)[:36]:36} {img.shape[1]}x{img.shape[0]} steps {T}"
          + (f" | C# vs ORT: loc {np.abs(lc - la).max():.2e} probs {np.abs(pc - pa).max():.2e} tokens {'same' if tc[0] == to[0] else 'DIFF'}"
             f" boxes {np.abs(tc[1] - to[1]).max() if len(tc[1]) == len(to[1]) and len(tc[1]) else 0:.0f}px" if ok else " | C# shape mismatch")
          + f" | ORT vs Paddle: probs {np.abs(pa - pp).max():.2e} tokens {'same' if to[0] == tp[0] else 'DIFF'}")
    for line in out:
        if line.startswith("run 2"):
            print("    C#", line)
