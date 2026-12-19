"""Benchmark sets in the shape of curiosity-ai/mosaik#2434, with ground truth. Local scoring only (IAM, FUNSD are
non-commercial); colour originals, not the classifier eval's grayscale thumbnails, and disjoint from build_eval.py's picks.
    python make_sets.py sets/"""
import io, json, os, random, sys, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
OUT = sys.argv[1]; API = "https://datasets-server.huggingface.co"
def get(url, tries=6):
    for i in range(tries):
        try: return urllib.request.urlopen(url, timeout=180).read()
        except Exception:
            if i == tries - 1: raise
            time.sleep(2 + 3 * i)
def rows(ds, split, offset, length, config="default"):
    q = urllib.parse.quote(ds, safe="")
    return json.loads(get(f"{API}/rows?dataset={q}&config={config}&split={split}&offset={offset}&length={length}"))["rows"]
def put(set_, name, img_bytes_or_im, truth):
    d = os.path.join(OUT, set_); os.makedirs(d, exist_ok=True)
    im = img_bytes_or_im if isinstance(img_bytes_or_im, Image.Image) else Image.open(io.BytesIO(img_bytes_or_im))
    im.convert("RGB").save(os.path.join(d, name + ".png"))
    open(os.path.join(d, name + ".txt"), "w", encoding="utf-8").write(truth)

# IAM lines (test, offset 300): 30 lines, CER; IAM pages: 6 pages of 8 lines from offset 400.
L = rows("Teklia/IAM-line", "test", 300, 100) + rows("Teklia/IAM-line", "test", 400, 100)
with ThreadPoolExecutor(8) as ex: imgs = list(ex.map(lambda r: Image.open(io.BytesIO(get(r["row"]["image"]["src"]))).convert("L"), L))
for i in range(30): put("iam_lines", f"line{i:02d}", imgs[i], L[i]["row"]["text"])
for p in range(6):
    page = Image.new("L", (2480, 3508), 255); y = 300; txt = []
    for k in range(100 + p * 8, 100 + (p + 1) * 8):
        im = imgs[k]; s = min(1.0, (2480 - 400) / im.width); im2 = im.resize((int(im.width * s), int(im.height * s)))
        page.paste(im2, (200, y)); y += im2.height + 60; txt.append(L[k]["row"]["text"])
    put("iam_pages", f"page{p:02d}", page, "\n".join(txt))
print("iam", flush=True)

# CORD v2 test receipts 60..80: every word of every valid line.
for r in rows("naver-clova-ix/cord-v2", "test", 60, 20):
    gt = json.loads(r["row"]["ground_truth"])
    lines = [" ".join(w["text"] for w in l["words"]) for l in gt["valid_line"]]
    put("cord", f"cord{r['row_idx']:04d}", get(r["row"]["image"]["src"]), "\n".join(lines))
print("cord", flush=True)

# Total-Text test: shuffled as build_eval.py does, the 30 after its 80; '#' (don't care) dropped.
samples = json.loads(get("https://huggingface.co/datasets/Voxel51/Total-Text-Dataset/resolve/main/samples.json"))["samples"]
test = [s for s in samples if "Test" in s["tags"]]; random.Random(3).shuffle(test)
for s in test[80:110]:
    words = [p["label"] for p in s["ground_truth_polylines"]["polylines"] if p["label"] != "#"]
    put("totaltext", os.path.splitext(os.path.basename(s["filepath"]))[0],
        get("https://huggingface.co/datasets/Voxel51/Total-Text-Dataset/resolve/main/" + s["filepath"]), " ".join(words))
print("totaltext", flush=True)

# FUNSD test forms (scanned forms: the RVL-CDIP 'table' class), 20 pages, every annotated word.
for r in rows("nielsr/funsd", "test", 0, 20, config="default"):
    put("funsd", f"funsd{r['row_idx']:02d}", get(r["row"]["image"]["src"]), " ".join(r["row"]["words"]))
print("funsd", flush=True)
