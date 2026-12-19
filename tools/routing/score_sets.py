"""Word F1 (bag of lower-cased words of 3+ characters, or any non-ASCII word: the corpus bench's score.py definition)
and CER per set and engine, plus median seconds per image.   python score_sets.py"""
import collections, glob, os, re, statistics, sys
import html, unicodedata
def norm(s, md=False, markup=False):
    if markup:
        s = re.sub(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>", " ", s); s = html.unescape(s)
        s = re.sub(r"\\[A-Za-z]+|[$^_{}]", " ", s)   # LaTeX commands and markup characters (math is not comparable with the Unicode truth)
    if md:
        s = re.sub(r"^#+\s*|^\s*[-*]\s+|\*\*|__|^\|?[-:| ]+\|?$", "", s, flags=re.M); s = s.replace("|", " ")
    s = unicodedata.normalize("NFKC", s).replace("\u00ad", "")
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", s)
    return " ".join(s.split())
def words(s): return collections.Counter(w for w in re.findall(r"\w+", s.lower()) if len(w) >= 3 or not w.isascii())   # single letters / digits are mostly math
from rapidfuzz.distance import Levenshtein
R = os.environ.get("ROUTING_WORK", "work")
SETS = ["iam_lines", "iam_pages", "cord", "totaltext", "funsd", "printed"]
ENG = ["myna", "nano", "florence", "paddle"]
def load(d, stem):
    for e in (".md", ".txt", ".html"):
        f = os.path.join(d, stem + e)
        if os.path.exists(f): return norm(open(f, encoding="utf-8").read(), e == ".md", True)
    return None
def times(eng, s):
    t = {}
    if eng == "myna":
        for l in (open(f"{R}/log/myna_bench_{s}.tsv") if os.path.exists(f"{R}/log/myna_bench_{s}.tsv") else []):
            p = l.rstrip("\n").split("\t")
            if len(p) == 2 and p[0].endswith(".png"): t[p[0][:-4]] = float(p[1]) / 1000
    elif eng == "florence":
        for l in (open(f"{R}/log/florence_{s}.tsv") if os.path.exists(f"{R}/log/florence_{s}.tsv") else []):
            p = l.split("\t")
            if len(p) == 2: t[p[0]] = float(p[1])
    elif eng == "paddle":
        f = f"{R}/log/paddle_{s}.log"
        if os.path.exists(f):
            for m in re.finditer(r"(\S+): \d+ blocks? in ([\d.]+)s", open(f).read()): t[m.group(1)] = float(m.group(2))
    elif eng == "nano":
        one = 0.0; tot = {}
        if os.path.exists(f"{R}/log/nano_times.txt"):
            for l in open(f"{R}/log/nano_times.txt"):
                p = l.split()
                if p[0] == "one": one = float(p[1])
                else: tot[p[0]] = (int(p[1]), float(p[2]))
        if s in tot: n, x = tot[s]; return [(x - one) / (n - 1) if n > 1 else x]   # amortised: load time removed
    return list(t.values())
def outdir(eng, s):
    return f"{R}/out/{eng}/{s}"
res = {}
dump = open(f"{R}/log/sets_pages.tsv", "w"); dump.write("set\tpage\tengine\tf1\tcer\n")
for s in SETS:
    stems = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{R}/sets/{s}/*.txt"))
    stems = [x for x in stems if os.path.exists(f"{R}/sets/{s}/{x}.png")]
    for e in ENG:
        f1s, cers = [], []
        for st in stems:
            truth = norm(open(f"{R}/sets/{s}/{st}.txt", encoding="utf-8").read())
            p = load(outdir(e, s), st)
            if p is None: continue
            pw, tw = words(p), words(truth); inter = sum((pw & tw).values())
            f1s.append(2 * inter / max(1, sum(pw.values()) + sum(tw.values())))
            cers.append(min(1.0, Levenshtein.distance(p, truth) / max(1, len(truth))))
            dump.write(f"{s}\t{st}\t{e}\t{f1s[-1]:.4f}\t{cers[-1]:.4f}\n")
        tm = times(e, s)
        res[s, e] = (len(f1s), len(stems), statistics.mean(f1s) if f1s else None, statistics.mean(cers) if cers else None, statistics.median(tm) if tm else None)
print(f"{'set':11}" + "".join(f"{e:>26}" for e in ENG)); print(" " * 11 + "      n    F1   CER  s/img" * len(ENG))
for s in SETS:
    row = f"{s:11}"
    for e in ENG:
        n, N, f1, c, t = res[s, e]
        row += f"{n:>4}/{N:<3}{f1:6.3f}{c:6.3f}{t if t is not None else float('nan'):7.2f}" if f1 is not None else f"{'-':>26}"
    print(row)
