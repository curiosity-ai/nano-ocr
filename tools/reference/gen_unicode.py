"""Writes src/NanoOcr/Core/Resources/pyunicode.bin: CPython's own Unicode database (unicodedata.unidata_version of the
interpreter that runs this) as run-length records, so PyUnicode reproduces str.isalpha(), unicodedata.category() and
friends exactly rather than through .NET's Unicode version.

Record per code point: category index (byte), bidi index (byte), combining class (byte), flags (ushort):
  1 isalpha 2 isdigit 4 isdecimal 8 isnumeric 16 isspace 32 isupper 64 islower 128 istitle 256 isprintable
  512 Brahmic name (textlines._BRAHMIC) 1024 LATIN in name 2048 GREEK or CYRILLIC in name
File: magic "PYU1", version string (byte length + ascii), category names, bidi names, then runs:
  uint32 start, byte cat, byte bidi, byte ccc, ushort flags  (each run lasts until the next start).
Run: python tools/reference/gen_unicode.py (from the repository root)."""
import struct
import sys
import unicodedata

BRAHMIC = ("DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA")
cats, bidis = [], []
def idx(lst, v):
    if v not in lst:
        lst.append(v)
    return lst.index(v)

runs, prev = [], None
for cp in range(0x110000):
    c = chr(cp)
    name = unicodedata.name(c, "")
    f = (c.isalpha() * 1 | c.isdigit() * 2 | c.isdecimal() * 4 | c.isnumeric() * 8 | c.isspace() * 16 | c.isupper() * 32
         | c.islower() * 64 | (unicodedata.category(c) == 'Lt') * 128 | c.isprintable() * 256 | name.startswith(BRAHMIC) * 512
         | ("LATIN" in name) * 1024 | ("GREEK" in name or "CYRILLIC" in name) * 2048)
    rec = (idx(cats, unicodedata.category(c)), idx(bidis, unicodedata.bidirectional(c)), unicodedata.combining(c), f)
    if rec != prev:
        runs.append((cp,) + rec)
        prev = rec
out = bytearray(b"PYU1")
v = unicodedata.unidata_version.encode()
out += bytes([len(v)]) + v
for lst in (cats, bidis):
    out += bytes([len(lst)])
    for s in lst:
        b = s.encode(); out += bytes([len(b)]) + b
out += struct.pack("<I", len(runs))
for r in runs:
    out += struct.pack("<IBBBH", *r)
path = sys.argv[1] if len(sys.argv) > 1 else "src/NanoOcr/Core/Resources/pyunicode.bin"
open(path, "wb").write(out)

# pynorm.bin: decompositions and primary composites for PyNormalize (NFC / NFD / NFKC / NFKD as unicodedata.normalize).
#   uint32 count; per entry: uint32 cp, byte compat (1 = <tag> mapping), byte n, n x uint32 mapping
#   uint32 count; per pair: uint32 first, uint32 second, uint32 composite
dec, comp = [], []
for cp in range(0x110000):
    if 0xAC00 <= cp <= 0xD7A3:
        continue   # Hangul syllables are algorithmic
    d = unicodedata.decomposition(chr(cp))
    if not d:
        continue
    compat = d.startswith("<")
    parts = [int(x, 16) for x in d.split() if not x.startswith("<")]
    dec.append((cp, compat, parts))
    if not compat and len(parts) == 2 and unicodedata.normalize("NFC", "".join(map(chr, parts))) == chr(cp):
        comp.append((parts[0], parts[1], cp))
nb = bytearray(struct.pack("<I", len(dec)))
for cp, compat, parts in dec:
    nb += struct.pack("<IBB", cp, compat, len(parts)) + b"".join(struct.pack("<I", x) for x in parts)
nb += struct.pack("<I", len(comp))
for a, b, c in comp:
    nb += struct.pack("<III", a, b, c)
open(path.replace("pyunicode.bin", "pynorm.bin"), "wb").write(nb)
print(len(dec), "decompositions", len(comp), "composites")
print(len(runs), "runs", len(out), "bytes, unicode", unicodedata.unidata_version)
