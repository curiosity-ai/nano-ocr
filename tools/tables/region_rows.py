"""Region-level ground truth: PaddleOCR-VL on each Myna table's crop instead of the whole page.

crops.py cuts each table block Myna found (on the pages PageRouting keeps with Myna) out of the page image, padded by
1.5% of the page's longer side, as <set>__<stem>__<idx>.png; `paddleocr-sharp parse` reads them into CROPS_OUT with a
log. For every Myna table this prints its set, stem, index, the summed TEDS of the annotated tables it holds (matched
as table_rows.py matches them) read from the crop, and PaddleOCR-VL's seconds for the crop.

usage: ODB_SCORER=<dir of score_odb.py> python region_rows.py CROPS_OUT CROPS_LOG SET:SAMPLE_JSON:MYNA_OUT ... > regions.tsv"""
import json, os, re, sys
sys.path.insert(0, os.environ.get("ODB_SCORER", "/home/user/omnidoc"))
import score_odb as S
from table_rows import paddle_times

def main(out, log, sets):
    t = paddle_times(log)
    print("set\tstem\tidx\tn_gt\tcrop_teds\tcrop_s")
    for spec in sets:
        name, sample, myna = spec.split(":")
        for p in json.load(open(sample, encoding="utf-8")):
            stem = os.path.splitext(p["page_info"]["image_path"])[0]
            gts = [d["html"] for d in p["layout_dets"] if not d.get("ignore") and d["category_type"] == "table" and d.get("html")]
            mt = json.load(open(os.path.join(myna, stem + ".tables.json"), encoding="utf-8"))[0]["tables"]
            hold = [[] for _ in mt]
            for g in gts:
                ms = [S.teds(g, x["html"]) for x in mt]
                if ms and max(ms) > 0: hold[max(range(len(ms)), key=lambda i: ms[i])].append(g)
            for i in range(len(mt)):
                key = f"{name}__{stem}__{i}"
                md = os.path.join(out, key + ".md")
                if not os.path.exists(md): continue
                _, tabs, _ = S.pred_parts(md)
                score = sum(max([S.teds(g, x) for x in tabs] or [0.0]) for g in hold[i])
                print(f"{name}\t{stem}\t{i}\t{len(hold[i])}\t{score}\t{t.get(key, float('nan'))}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
