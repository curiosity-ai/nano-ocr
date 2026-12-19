"""Fit and evaluate the table-escalation model from the rows of table_rows.py (local, licensed data).

usage: python fit.py [--delta 0.1] [--features a,b,c] [--train SETS] [--test SETS] rows_*.tsv

Prints per-feature AUCs (tables), a forward selection of up to --max features by page-grouped cross-validation
(leave one page out), the fitted coefficients on all rows (standardised and raw), and the cost/quality curve of the page
policy "escalate when a table's risk reaches t" (cross-validated risks, or train -> test with --train/--test)."""
import argparse, collections, csv, math, numpy as np

def load(paths):
    """The rows, with the derived table features: t_multirow (two rows or more), t_emp_x / t_amb_x (empty share and
    column ambiguity of multi-row tables)."""
    R = []
    for p in paths: R += list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))
    for r in R:
        if r["kind"] != "table": continue
        m = 1.0 if math.exp(float(r["t_final_rows"])) - 1 >= 2 - 1e-9 else 0.0
        r["t_multirow"] = m; r["t_emp_x"] = float(r["t_final_empty"]) * m; r["t_amb_x"] = float(r["t_amb_col"]) * m
    return R

def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, int)
    p = y.sum(); q = len(y) - p
    if p == 0 or q == 0: return float("nan")
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        m = x == v; r[m] = r[m].mean()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * q)

def logreg(X, y, lam=1.0, w=None):
    """L2-penalised logistic regression by Newton's method (intercept not penalised). X standardised."""
    n, d = X.shape; A = np.hstack([np.ones((n, 1)), X]); b = np.zeros(d + 1); w = np.ones(n) if w is None else w
    P = lam * np.eye(d + 1); P[0, 0] = 0
    for _ in range(100):
        z = A @ b; p = 1 / (1 + np.exp(-z))
        g = A.T @ (w * (p - y)) + P @ b
        H = (A * (w * p * (1 - p))[:, None]).T @ A + P
        step = np.linalg.solve(H, g); b -= step
        if np.abs(step).max() < 1e-9: break
    return b

class Model:
    def __init__(self, names, lam=1.0): self.names, self.lam = names, lam
    def fit(self, rows, y):
        X = np.array([[float(r[k]) for k in self.names] for r in rows])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.b = logreg((X - self.mu) / self.sd, np.asarray(y, float), self.lam)
        return self
    def predict(self, rows):
        X = np.array([[float(r[k]) for k in self.names] for r in rows])
        return 1 / (1 + np.exp(-(self.b[0] + ((X - self.mu) / self.sd) @ self.b[1:])))
    def raw(self):
        """(intercept, coefficients) on the unstandardised features."""
        c = self.b[1:] / self.sd
        return self.b[0] - (c * self.mu).sum(), c

def cv_predict(rows, y, names, lam=1.0):
    """Leave one page out."""
    pages = sorted({(r["set"], r["stem"]) for r in rows}); out = np.zeros(len(rows))
    for pg in pages:
        te = [i for i, r in enumerate(rows) if (r["set"], r["stem"]) == pg]
        tr = [i for i, r in enumerate(rows) if (r["set"], r["stem"]) != pg]
        yt = np.asarray([y[i] for i in tr])
        if yt.min() == yt.max(): out[te] = yt.mean(); continue
        m = Model(names, lam).fit([rows[i] for i in tr], yt)
        out[te] = m.predict([rows[i] for i in te])
    return out

ROUTED = {"Handwritten", "Mixed", "DocumentPhoto"}   # categories PageRouting already sends to PaddleOCR-VL (Photo: Florence-2)

def curve(R, risk_t, risk_p=None, routed=False, agg=max):
    """Page policy: escalate a page when its score reaches t; the score aggregates (agg: max or sum) its tables' risks
    and its missed-table risk. risk_t: {(set, stem, idx): risk}; risk_p: {(set, stem): risk} or None. With routed, only
    the pages PageRouting keeps with Myna are candidates (the others are read by PaddleOCR-VL anyway and count with its
    TEDS in every policy)."""
    pages = collections.OrderedDict()
    for r in R:
        k = (r["set"], r["stem"])
        pg = pages.setdefault(k, dict(gain=0.0, my=0.0, pa=0.0, n=0, s=float(r["paddle_s"]), risks=[], cat=r["category"], tabs=0))
        pg["gain"] += float(r["gain"]); pg["my"] += float(r["myna_teds"]); pg["pa"] += float(r["paddle_teds"]); pg["n"] += int(r["n_gt"])
        if r["kind"] == "table":
            pg["tabs"] += 1; pg["risks"].append(risk_t[(r["set"], r["stem"], r["idx"])])
        elif risk_p is not None:
            pg["risks"].append(risk_p[k])
    P0 = list(pages.values()); N = sum(p["n"] for p in P0)
    P = [p for p in P0 if not (routed and p["cat"] in ROUTED)]
    base = sum(p["pa"] for p in P0 if routed and p["cat"] in ROUTED)
    for p in P: p["score"] = agg(p["risks"]) if p["risks"] else -1.0
    def at(sel):
        teds = (base + sum(p["pa"] if s else p["my"] for p, s in zip(P, sel))) / N
        return dict(pages=sum(sel), teds=teds, sec=sum(p["s"] for p, s in zip(P, sel) if s))
    never = at([False] * len(P))["teds"]
    allp = at([True] * len(P)); tab = at([p["tabs"] > 0 for p in P]); cat = at([p["cat"] == "TableOrComplex" for p in P])
    pts = [(t, at([p["score"] >= t for p in P])) for t in sorted({p["score"] for p in P if p["score"] >= 0}, reverse=True)]
    return P, N, never, allp, tab, cat, pts

def two_stage(T, real, bad, lam=1.0, delta=0.1, train=None):
    """Risk = P(real table | real features) x P(PaddleOCR-VL gains > delta | bad features, real table). With train (a
    list of row indices) the models are fitted on those rows and applied to all; without, leave one page out."""
    yreal = [int(int(r["n_gt"]) > 0) for r in T]; ybad = [int(float(r["gain"]) > delta) for r in T]
    if train is not None:
        m1 = Model(real, lam).fit([T[i] for i in train], [yreal[i] for i in train])
        m2 = Model(bad, lam).fit([T[i] for i in train if yreal[i]], [ybad[i] for i in train if yreal[i]])
        return m1.predict(T) * m2.predict(T), (m1, m2)
    pr = cv_predict(T, yreal, real, lam); pb = np.zeros(len(T))
    for pg in sorted({(r["set"], r["stem"]) for r in T}):
        te = [i for i, r in enumerate(T) if (r["set"], r["stem"]) == pg]
        tr = [i for i, r in enumerate(T) if (r["set"], r["stem"]) != pg and yreal[i]]
        pb[te] = Model(bad, lam).fit([T[i] for i in tr], [ybad[i] for i in tr]).predict([T[i] for i in te])
    return pr * pb, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+"); ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--features", default="", help="one-stage table model (default: forward selection)")
    ap.add_argument("--real", default="", help="two-stage: features of P(real table)")
    ap.add_argument("--bad", default="", help="two-stage: features of P(PaddleOCR-VL gains | real table)")
    ap.add_argument("--max", type=int, default=4); ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--missed", default="", help="page features of the missed-table model (pages without a Myna table)")
    ap.add_argument("--routed", action="store_true"); ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--train", default=""); ap.add_argument("--test", default="")
    a = ap.parse_args()
    R = load(a.rows); T = [r for r in R if r["kind"] == "table"]
    y = [int(float(r["gain"]) > a.delta) for r in T]
    trs, tes = (a.train.split(","), a.test.split(",")) if a.train else (None, None)
    tri = [i for i, r in enumerate(T) if r["set"] in trs] if trs else None
    print(f"{len({(r['set'], r['stem']) for r in R})} pages, {len(T)} Myna tables ({sum(int(r['n_gt']) > 0 for r in T)} hold an annotated table), "
          f"{sum(y)} gain > {a.delta}; {sum(int(r['gt_tables']) for r in R if r['kind'] == 'page')} annotated tables, "
          f"{sum(int(r['n_gt']) for r in R if r['kind'] == 'page')} of them missed")
    feats = [k for k in T[0] if k.startswith("t_") or k.startswith("p_")]
    if not a.quiet:
        res = sorted(((auc([float(r[k]) for r in T], y), k) for k in feats), key=lambda t: -abs(t[0] - 0.5))
        print("univariate AUC:", " ".join(f"{k}={v:.2f}" for v, k in res[:20]))
    if a.real:
        real, bad = a.real.split(","), a.bad.split(",")
        risk_v, _ = two_stage(T, real, bad, a.lam, a.delta)
        print(f"two-stage {real} x {bad}: LOPO AUC {auc(risk_v, y):.3f}")
        _, (m1, m2) = two_stage(T, real, bad, a.lam, a.delta, train=list(range(len(T))))
        for nm, m in (("real", m1), ("bad", m2)):
            b0, c = m.raw(); print(f"  {nm}: intercept {b0:+.4f} " + " ".join(f"{n}={v:+.4f}" for n, v in zip(m.names, c)))
        if tri is not None:
            risk_v, _ = two_stage(T, real, bad, a.lam, a.delta, train=tri)
    else:
        if a.features: names = a.features.split(",")
        else:
            names = []
            for _ in range(a.max):
                best = max((auc(cv_predict(T, y, names + [k], a.lam), y), k) for k in feats if k not in names)
                names.append(best[1]); print(f"  + {best[1]}: LOPO AUC {best[0]:.3f}")
        risk_v = cv_predict(T, y, names, a.lam)
        print(f"features {names}: LOPO AUC {auc(risk_v, y):.3f}")
        m = Model(names, a.lam).fit(T, y); b0, c = m.raw()
        print("  raw: intercept", f"{b0:+.4f}", " ".join(f"{n}={v:+.4f}" for n, v in zip(names, c)))
        if tri is not None:
            risk_v = Model(names, a.lam).fit([T[i] for i in tri], [y[i] for i in tri]).predict(T)
    risk = {(r["set"], r["stem"], r["idx"]): v for r, v in zip(T, risk_v)}
    PR = [r for r in R if r["kind"] == "page" and float(r["p_tables"]) == 0]
    yp = [int(float(r["gain"]) > a.delta) for r in PR]
    prisk = None
    if a.missed:
        mnames = a.missed.split(",")
        cvp = cv_predict(PR, yp, mnames, a.lam)
        print(f"missed-table model {mnames}: {len(PR)} pages without a Myna table, {sum(yp)} with a missed table; LOPO AUC {auc(cvp, yp):.3f}")
        b0, c = Model(mnames, a.lam).fit(PR, yp).raw()
        print("  raw: intercept", f"{b0:+.4f}", " ".join(f"{n}={v:+.4f}" for n, v in zip(mnames, c)))
        if trs:
            trp = [i for i, r in enumerate(PR) if r["set"] in trs]
            cvp = Model(mnames, a.lam).fit([PR[i] for i in trp], [yp[i] for i in trp]).predict(PR)
        prisk = collections.defaultdict(float, {(r["set"], r["stem"]): v for r, v in zip(PR, cvp)})
    if trs:
        R = [r for r in R if r["set"] in tes]
        te = [i for i, r in enumerate(T) if r["set"] in tes]
        print(f"train {trs} -> test {tes}: table AUC {auc([risk_v[i] for i in te], [y[i] for i in te]):.3f}")
    P, N, never, allp, tab, cat, pts = curve(R, risk, prisk, routed=a.routed)
    gain_all = allp["teds"] - never
    def line(name, d): print(f"  {name:28} pages {d['pages']:3} ({d['pages'] / len(P):4.0%})  paddle {d['sec']:7.0f} s ({d['sec'] / max(allp['sec'], 1):4.0%})"
                             f"  TEDS {d['teds']:.3f}  recovered {(d['teds'] - never) / gain_all if gain_all else 0:5.0%}")
    print(f"{len(P)} candidate pages, {N} annotated tables; never: TEDS {never:.3f}")
    line("every candidate page", allp); line("every page with a table", tab); line("TableOrComplex pages", cat)
    for t, d in pts:
        if not a.quiet or d["pages"] % 3 == 0: line(f"risk >= {t:.3f}", d)

if __name__ == "__main__":
    main()
