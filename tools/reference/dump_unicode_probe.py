"""Fixture for PyUnicodeTests: Python's answers for a sample of strings (tests/fixtures/unicode/probe.json)."""
import json, os, random, sys, unicodedata
sys.path.insert(0, os.environ.get("MYNA_OCR_SRC") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "myna-ocr"))  # the upstream Myna OCR checkout
from myna_ocr import render, textlines, lexicon
random.seed(1)
pool = [chr(c) for c in list(range(0x20, 0x250)) + list(range(0x370, 0x530)) + list(range(0x590, 0x700))
        + list(range(0x900, 0xE00)) + list(range(0x3040, 0x3100)) + list(range(0x4E00, 0x4E80)) + [0x00AD, 0x2010, 0x1D49C, 0x2160, 0xB2]]
cases = ["", "abc", "ABC", "Abc", "x-", "Stroh-", "TREC-", "co-", "4-", "naïve", "ﬁ", "Ⅻ", "²", "_a", "ab\u00ad"]
cases += ["".join(random.choice(pool) for _ in range(random.randint(1, 8))) for _ in range(3000)]
render.VOCAB = {"cooperation", "co", "operation", "well", "known"}
out = []
for s in cases:
    out.append({"s": s, "isalpha": s.isalpha(), "isdigit": s.isdigit(), "isupper": s.isupper(), "islower": s.islower(),
                "isalnum": s.isalnum(), "isspace": s.isspace(), "strip": s.strip(), "split": s.split(),
                "rtl": textlines.rtl_share(s), "words": lexicon._words(s),
                "cat": [unicodedata.category(c) for c in s], "bidi": [unicodedata.bidirectional(c) for c in s],
                "first": (m.group(1) if (m := render._FIRST.match(s)) else None),
                "hj": [render.hyphen_join(s, t) for t in ("operation", "Well", "known", "x", "9")]})
for a, b in [("co-", "operation"), ("well-", "known"), ("TREC-", "8x"), ("a-", "b")]:
    out.append({"pair": [a, b], "hj": render.hyphen_join(a, b)})
d = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "unicode")
os.makedirs(d, exist_ok=True)
json.dump(out, open(os.path.join(d, "probe.json"), "w", encoding="utf-8"), ensure_ascii=False)
print(len(out), "cases")

# normalization probe: every form on single code points of interest and random strings
random.seed(2)
norm_pool = pool + [chr(c) for c in list(range(0xAC00, 0xAC40)) + list(range(0x1100, 0x1200)) + list(range(0x300, 0x370))
                    + list(range(0xFB00, 0xFB50)) + list(range(0x1E00, 0x1F00)) + list(range(0x2000, 0x2100)) + list(range(0x3300, 0x3400))]
ns = [chr(c) for c in range(0x80, 0x3400)] + ["".join(random.choice(norm_pool) for _ in range(random.randint(1, 6))) for _ in range(5000)]
json.dump([{"s": s, **{f: unicodedata.normalize(f, s) for f in ("NFC", "NFD", "NFKC", "NFKD")}} for s in ns],
          open(os.path.join(d, "norm.json"), "w", encoding="utf-8"), ensure_ascii=False)
