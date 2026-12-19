"""Cut each table block Myna found out of its page image, for PaddleOCR-VL on the region alone (region_rows.py).

Only the pages PageRouting keeps with Myna (the others are read by PaddleOCR-VL anyway). The box comes from
<stem>.tables.json (`nano-ocr --tables`), padded by 1.5% of the page's longer side.

usage: python crops.py OUT MYNA_ROOT rows_<set>.tsv:<image dir> ...   (MYNA_ROOT/<set>/<stem>.tables.json)"""
import csv, json, os, sys
from PIL import Image

ROUTED = {"Handwritten", "Mixed", "DocumentPhoto"}

def main(out, myna, specs):
    os.makedirs(out, exist_ok=True)
    n = 0
    for spec in specs:
        rows, images = spec.split(":", 1)
        files = {os.path.splitext(f)[0]: f for f in os.listdir(images)}
        for r in csv.DictReader(open(rows, encoding="utf-8"), delimiter="\t"):
            if r["kind"] != "table" or r["category"] in ROUTED: continue
            js = json.load(open(os.path.join(myna, r["set"], r["stem"] + ".tables.json"), encoding="utf-8"))[0]
            x0, y0, x1, y1 = js["tables"][int(r["idx"])]["box"]
            im = Image.open(os.path.join(images, files[r["stem"]])).convert("RGB")
            sx, sy = im.size[0] / js["width"], im.size[1] / js["height"]
            p = 0.015 * max(im.size)
            box = (max(0, int(x0 * sx - p)), max(0, int(y0 * sy - p)), min(im.size[0], int(x1 * sx + p)), min(im.size[1], int(y1 * sy + p)))
            im.crop(box).save(os.path.join(out, f"{r['set']}__{r['stem']}__{r['idx']}.png")); n += 1
    print(n, "crops")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
