"""Per-table ground truth for the table-escalation model: one row per Myna table and one per page, as TSV.

For every page of an OmniDocBench set read by `nano-ocr --slanet --tables --classify` (OUT/<stem>.tables.json, with the
classifier's verdicts in the run's stderr log) and by PaddleOCR-VL (`paddleocr-sharp parse`, PADDLE/<stem>.md and its
log, for the page time), each annotated table is scored (TEDS, the OmniDocBench sample scorer's own `teds()`) against
every table Myna wrote and every table PaddleOCR-VL wrote. An annotated table belongs to the Myna table it matches best
(TEDS > 0); its gain is PaddleOCR-VL's TEDS less Myna's. A Myna table's row carries its features and the summed gain of
the annotated tables it holds (0 when it holds none: a table PaddleOCR-VL cannot improve in this metric); a page row
carries the page features and the gain of the annotated tables no Myna table holds (missed tables).

usage: ODB_SCORER=<dir of score_odb.py> python table_rows.py SET SAMPLE_JSON MYNA_OUT MYNA_LOG PADDLE_OUT PADDLE_LOG > rows.tsv

OmniDocBench is for research only: the rows are derived data and stay local."""
import json, os, re, sys
sys.path.insert(0, os.environ.get("ODB_SCORER", "/home/user/omnidoc"))
import score_odb as S

def paddle_times(log):
    t = {}
    for m in re.finditer(r"(\S[^\n]*?): \d+ blocks in ([0-9.]+)s", open(log, encoding="utf-8", errors="replace").read()):
        t[m.group(1).strip().split("      ")[-1].strip()] = float(m.group(2))
    return t

def categories(log):
    c = {}
    for line in open(log, encoding="utf-8", errors="replace"):
        m = re.match(r"(.*): page (\d+): (\w+) \(", line)
        if m: c[os.path.splitext(os.path.basename(m.group(1)))[0]] = m.group(3)
    return c

def main(setname, sample, myna, mlog, paddle, plog):
    pt, cat = paddle_times(plog), categories(mlog)
    tf, pf = None, None
    out = []
    for p in json.load(open(sample, encoding="utf-8")):
        stem = os.path.splitext(p["page_info"]["image_path"])[0]
        dets = [d for d in p["layout_dets"] if not d.get("ignore")]
        gts = [d["html"] for d in dets if d["category_type"] == "table" and d.get("html")]
        js = json.load(open(os.path.join(myna, stem + ".tables.json"), encoding="utf-8"))[0]
        mt = js["tables"]
        pp = os.path.join(paddle, stem + ".md")
        _, ptabs, _ = S.pred_parts(pp) if os.path.exists(pp) else ("", [], [])
        if tf is None:
            tf, pf = list(mt[0]["features"]) if mt else None, list(js["features"])
        gain = [0.0] * len(mt); mteds = [0.0] * len(mt); pteds = [0.0] * len(mt); ngt = [0] * len(mt)
        miss_gain, miss_n, miss_p = 0.0, 0, 0.0
        for g in gts:
            ms = [S.teds(g, t["html"]) for t in mt]
            ps = max([S.teds(g, x) for x in ptabs] or [0.0])
            if ms and max(ms) > 0:
                k = max(range(len(ms)), key=lambda i: ms[i])
                gain[k] += ps - ms[k]; mteds[k] += ms[k]; pteds[k] += ps; ngt[k] += 1
            else:
                miss_gain += ps; miss_n += 1; miss_p += ps
        page = dict(set=setname, stem=stem, kind="page", idx=-1, n_gt=miss_n, myna_teds=0.0, paddle_teds=miss_p, gain=miss_gain,
                    gt_tables=len(gts), myna_tables=len(mt), paddle_tables=len(ptabs), paddle_s=pt.get(stem, float("nan")),
                    category=cat.get(stem, "?"), lang=p["page_info"]["page_attribute"]["language"],
                    source=p["page_info"]["page_attribute"]["data_source"])
        page.update({"p_" + k: v for k, v in js["features"].items()})
        out.append(page)
        for i, t in enumerate(mt):
            r = dict(page, kind="table", idx=i, n_gt=ngt[i], myna_teds=mteds[i], paddle_teds=pteds[i], gain=gain[i],
                     risk=t["risk"])
            r.update({"t_" + k: v for k, v in t["features"].items()})
            out.append(r)
    cols = []
    for r in out:
        for k in r:
            if k not in cols: cols.append(k)
    print("\t".join(cols))
    for r in out:
        print("\t".join(str(r.get(k, "")) for k in cols))

if __name__ == "__main__":
    main(*sys.argv[1:7])
