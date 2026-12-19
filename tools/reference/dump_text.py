"""Fixtures for the PDF text layer (pdfpage, textlines, shrike/extract, pipeline's text-layer helpers):
tests/fixtures/text/<doc>/p<N>/... for every page of every PDF in tests/data, plus rotated variants of two of them
(written to tests/fixtures/text/docs/, /Rotate 90 / 180 / 270 set with pdfium), plus synthetic character layers
(synthetic.json) that reach the branches the corpus does not (Brahmic, RTL, PUA, CMEX, overlays, quarter turns).

Per page:
  gray.bin              load_page's rendered bitmap, raw uint8 rows (shape in page.json)
  page.json             load_page's PdfPage: chars (every field), rules, image area / boxes, checkboxes, scale, ...
  layer.json            page_from_pdf's text-layer steps in order (_cmex_delimiters, overlay_dups, _layer_glyph_fixes,
                        _pua_symbols, _ligature_codes, _ink_artefact_spaces, _upright_turn, turn, words, segments,
                        _dropped_ligatures, _side_turn) with the state after each
  turn<k>.json          turn(pg, k) for k = 1..3: the turned chars, rules, image box, words and segments
  shrike.json           shrike.extract.extract_page(path, index)
  vocab.json            (per run) every lexicon query the helpers made and its answer

Strings are written as lists of code points (Python strings may hold lone surrogates). Floats are exact (repr).
Run from the repository root:  /home/user/pyref/bin/python tools/reference/dump_text.py [--out DIR] [--models DIR]
"""
import argparse
import json
import os
import random
import shutil
import sys
import unicodedata

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as R
from pypdfium2 import _library_scope as _pdfium_lib

from myna_ocr import pdfpage, pipeline, render, textlines
from myna_ocr.shrike import extract as shx

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))


def cp(s):
    return [ord(c) for c in s]


def fl(a):
    return np.asarray(a, np.float64).tolist()


class Vocab:
    """render.VOCAB recording every query (the C# tests answer from the recording and fail on an unrecorded query)."""

    def __init__(self, inner):
        self.inner = inner
        self.q = {}

    def __contains__(self, w):
        r = w in self.inner
        self.q[w] = bool(r)
        return r

    def __bool__(self):
        return True

    def __len__(self):
        return 1


def chars_json(ch):
    return dict(text=[cp(t) for t in ch.text], loose=fl(ch.loose), tight=fl(ch.tight), size=fl(ch.size),
                quarter=np.asarray(ch.quarter).astype(int).tolist(), generated=np.asarray(ch.generated).tolist(),
                weight=np.asarray(ch.weight).astype(int).tolist(), invisible=np.asarray(ch.invisible).tolist(),
                unmapped=int(ch.unmapped), unmapped_math=int(ch.unmapped_math), font=[cp(f) for f in ch.font],
                flags=np.asarray(ch.flags).astype(int).tolist(),
                origin=[[None if v != v else v for v in r] for r in fl(ch.origin)],
                fill=np.asarray(ch.fill).astype(int).tolist())


def word_json(w):
    return dict(text=cp(w.text), box=fl(w.box), loose=fl(w.loose), size=float(w.size), bold=float(w.bold),
                quarter=int(w.quarter), chars=[int(c) for c in w.chars])


def segs_json(segs):
    return [dict(text=cp(s.text), box=fl(s.box), loose=fl(s.loose), size=float(s.size), bold=float(s.bold),
                 quarter=int(s.quarter), line=int(s.line), words=[word_json(w) for w in s.words]) for s in segs]


def page_json(pg):
    return dict(h=int(pg.gray.shape[0]), w=int(pg.gray.shape[1]), scale=float(pg.scale), rotation=int(pg.rotation),
                image_area=float(pg.image_area), image_box=None if pg.image_box is None else [float(v) for v in pg.image_box],
                image_boxes=[[float(v) for v in b] for b in pg.image_boxes], rules=fl(pg.rules),
                rule_fill=np.asarray(pg.rule_fill).astype(int).tolist(), vrules=fl(pg.vrules),
                vrule_fill=np.asarray(pg.vrule_fill).astype(int).tolist(), turned=int(pg.turned),
                checkboxes=[[float(v) for v in b[:4]] + [b[4]] for b in pg.checkboxes], chars=chars_json(pg.chars))


def shrike_json(p):
    def word(w):
        d = dict(w)
        d["text"] = cp(w["text"])
        d["color"] = list(w["color"])
        d["chars"] = [list(c) for c in w["chars"]]
        return d

    def rule(r):
        d = dict(r)
        d["color"] = list(r["color"])
        return d
    return dict(words=[word(w) for w in p["words"]], rules=[rule(r) for r in p["rules"]], wh=list(p["wh"]),
                images=[list(b) for b in p["images"]], n_visible_chars=p["n_visible_chars"])


def layer_steps(pg):
    """page_from_pdf's text-layer steps, in its order, on a deep enough copy of the page's chars."""
    gray, ch = pg.gray, pg.chars
    out = {}
    if ch.font:
        pipeline._cmex_delimiters(ch)
    out["after_cmex"] = dict(text=[cp(t) for t in ch.text], invisible=np.asarray(ch.invisible).tolist(),
                             tight=fl(ch.tight), loose=fl(ch.loose))
    od = pipeline.overlay_dups(ch)
    out["overlay"] = [int(i) for i in od]
    for i in od:
        ch.invisible[i] = True
    pipeline._layer_glyph_fixes(ch)
    out["after_glyph_fixes"] = dict(text=[cp(t) for t in ch.text], invisible=np.asarray(ch.invisible).tolist(),
                                    absorbed=sorted(int(i) for i in getattr(ch, "absorbed", ())))
    pipeline._pua_symbols(ch)
    pipeline._ligature_codes(ch)
    out["after_lig"] = [cp(t) for t in ch.text]
    ch.ink_sp = pipeline._ink_artefact_spaces(ch, gray)
    out["ink_sp"] = sorted(int(i) for i in ch.ink_sp)
    vis = [i for i in range(len(ch)) if not ch.invisible[i] and not ch.text[i].isspace()]
    out["reads_rightwards"] = bool(pipeline._reads_rightwards(ch, vis))
    k = pipeline._upright_turn(ch, vis)
    out["upright"] = int(k)
    out["quarter_after_upright"] = np.asarray(ch.quarter).astype(int).tolist()
    if k:
        pg = pdfpage.turn(pg, k)
        ch = pg.chars
        out["turned"] = page_json(pg)
    ws = textlines.words(ch)
    out["words"] = [word_json(w) for w in ws]
    tsegs = textlines.segments(ws)
    out["segments"] = segs_json(tsegs)
    pipeline._dropped_ligatures(tsegs, ch)
    out["segments_lig"] = segs_json(tsegs)
    out["side"] = int(pipeline._side_turn(ch, vis))
    mi = [i for i in range(len(ch)) if pipeline._is_math_font(ch.font[i]) and not ch.text[i].isspace()] if ch.font else []
    out["math_font_chars"] = mi
    out["wd2"] = [i for i in range(len(ch)) if ch.font and pipeline._is_wd2_font(ch.font[i])]
    return out


def copy_page(pg):
    import copy
    return copy.deepcopy(pg)


def dump_pdf(path, out_dir, models_vocab):
    name = os.path.splitext(os.path.basename(path))[0]
    _pdfium_lib.destroy_lib(); _pdfium_lib.init_lib()   # as Converter.convert: a fresh library per document
    pdf = pdfium.PdfDocument(path)
    n = len(pdf)
    for i in range(n):
        pg = pdfpage.load_page(pdf, i, pipeline.DPI)
        d = os.path.join(out_dir, name, f"p{i}")
        os.makedirs(d, exist_ok=True)
        np.ascontiguousarray(pg.gray, np.uint8).tofile(os.path.join(d, "gray.bin"))
        pj = page_json(pg)
        pj["page_size"] = list(pdfpage.PAGE_SIZES[(id(pdf), i)])
        json.dump(pj, open(os.path.join(d, "page.json"), "w"))
        for k in (1, 2, 3):
            t = pdfpage.turn(copy_page(pg), k)
            tj = page_json(t)
            ws = textlines.words(t.chars)
            tj["words"] = [word_json(w) for w in ws]
            tj["segments"] = segs_json(textlines.segments(ws))
            json.dump(tj, open(os.path.join(d, f"turn{k}.json"), "w"))
        render.VOCAB = models_vocab
        json.dump(layer_steps(copy_page(pg)), open(os.path.join(d, "layer.json"), "w"))
        json.dump(shrike_json(shx.extract_page(path, i)), open(os.path.join(d, "shrike.json"), "w"))
        print(name, i, len(pg.chars), "chars", pg.gray.shape)
    pdf.close()


def rotated_variants(src, out_dir):
    out = []
    base = os.path.splitext(os.path.basename(src))[0]
    for rot in (1, 2, 3):
        pdf = pdfium.PdfDocument(src)
        for i in range(len(pdf)):
            R.FPDFPage_SetRotation(pdf[i].raw, rot)
        p = os.path.join(out_dir, f"{base}_r{90 * rot}.pdf")
        pdf.save(p)
        pdf.close()
        out.append(p)
    return out


def objects_pdf(out_path):
    """A PDF of page objects the corpus lacks: invisible-mode text, text under a white box, off-page text, white text,
    turned and slanted text, thin rules (filled, stroked, dashed, a run drawn in pieces), stroked squares with and without
    a drawn X (check boxes), an image object, a link annotation and a web link."""
    import ctypes
    pdf = pdfium.PdfDocument.new()
    raw = pdf.raw
    pg = R.FPDFPage_New(raw, 0, 612.0, 792.0)

    def text(s, x, y, size=12.0, mode=None, rgb=None, m=None, font=b"Helvetica"):
        o = R.FPDFPageObj_NewTextObj(raw, font, size)
        ws = (s + "\0").encode("utf-16-le")
        R.FPDFText_SetText(o, ctypes.cast(ctypes.c_char_p(ws), ctypes.POINTER(R.FPDF_WCHAR)))
        if mode is not None:
            R.FPDFTextObj_SetTextRenderMode(o, mode)
        if rgb is not None:
            R.FPDFPageObj_SetFillColor(o, *rgb, 255)
        a, b, c, d = m or (1, 0, 0, 1)
        R.FPDFPageObj_Transform(o, a, b, c, d, x, y)
        R.FPDFPage_InsertObject(pg, o)

    def path(pts, close=False, fill=0, stroke=1, width=1.0, rgb=(0, 0, 0), dash=None):
        o = R.FPDFPageObj_CreateNewPath(*pts[0])
        for q in pts[1:]:
            R.FPDFPath_LineTo(o, *q)
        if close:
            R.FPDFPath_Close(o)
        R.FPDFPath_SetDrawMode(o, fill, stroke)
        R.FPDFPageObj_SetStrokeWidth(o, width)
        R.FPDFPageObj_SetStrokeColor(o, *rgb, 255)
        R.FPDFPageObj_SetFillColor(o, *rgb, 255)
        if dash:
            arr = (ctypes.c_float * len(dash))(*dash)
            R.FPDFPageObj_SetDashArray(o, arr, len(dash), 0.0)
        R.FPDFPage_InsertObject(pg, o)

    def rect(x, y, w, h, rgb=(0, 0, 0), fill=1, stroke=0):
        o = R.FPDFPageObj_CreateNewRect(x, y, w, h)
        R.FPDFPath_SetDrawMode(o, fill, stroke)
        R.FPDFPageObj_SetFillColor(o, *rgb, 255)
        R.FPDFPageObj_SetStrokeColor(o, *rgb, 255)
        R.FPDFPage_InsertObject(pg, o)

    text("Visible heading text for the layer", 72, 720, 18)
    text("An ordinary line of body text, office affine flow.", 72, 690)
    text("Hidden OCR layer words in render mode three", 72, 660, mode=3)
    text("Covered by a white box afterwards", 72, 630)
    rect(70, 625, 260, 20, rgb=(255, 255, 255))
    text("Off the page entirely", 700, 600)
    text("Light grey text", 72, 570, rgb=(250, 250, 250))
    text("Running down the page", 540, 500, m=(0, -1, 1, 0))
    text("Running up the page", 560, 300, m=(0, 1, -1, 0))
    text("Slanted at thirty degrees", 300, 400, m=(0.866, 0.5, -0.5, 0.866))
    text("Upside down words here", 400, 150, m=(-1, 0, 0, -1))
    text("See https://example.com/page for more", 72, 540)
    text("struck and underlined", 72, 510)
    rect(72, 513, 120, 0.8)                                    # a strike through
    rect(72, 507, 60, 0.6, rgb=(200, 0, 0))                    # an underline drawn in two pieces
    rect(132.5, 507, 60, 0.6, rgb=(200, 0, 0))
    path([(72, 480), (400, 480)], width=1.0)                   # a stroked rule
    path([(72, 470), (400, 470)], width=0.5, dash=[3, 2])      # dashed
    path([(450, 200), (450, 400)], width=1.0)                  # vertical
    rect(72, 455, 300, 0.3, rgb=(255, 255, 255))               # near-white rule
    for k, x in enumerate((72, 100, 128)):                    # check boxes: stroked squares, the first two with an X
        path([(x, 420), (x + 10, 420), (x + 10, 430), (x, 430)], close=True, width=0.6)
        if k < 2:
            path([(x + 2, 422), (x + 8, 428)], width=0.6)
            path([(x + 2, 428), (x + 8, 422)], width=0.6)
    text("Option", 145, 421, 9)
    img = R.FPDFPageObj_NewImageObj(raw)
    bm = R.FPDFBitmap_Create(40, 30, 0)
    R.FPDFBitmap_FillRect(bm, 0, 0, 40, 30, 0xFF808080)
    R.FPDFBitmap_FillRect(bm, 5, 5, 20, 10, 0xFF000000)
    R.FPDFImageObj_SetBitmap(None, 0, img, bm)
    R.FPDFImageObj_SetMatrix(img, 160.0, 0, 0, 120.0, 300.0, 600.0)
    R.FPDFPage_InsertObject(pg, img)
    thin = R.FPDFPageObj_NewImageObj(raw)                      # a rule drawn as a tiny image
    R.FPDFImageObj_SetBitmap(None, 0, thin, bm)
    R.FPDFImageObj_SetMatrix(thin, 200.0, 0, 0, 1.0, 72.0, 100.0)
    R.FPDFPage_InsertObject(pg, thin)
    R.FPDFBitmap_Destroy(bm)
    an = R.FPDFPage_CreateAnnot(pg, R.FPDF_ANNOT_LINK)
    r = R.FS_RECTF(72.0, 700.0, 300.0, 688.0)
    R.FPDFAnnot_SetRect(an, ctypes.byref(r))
    R.FPDFAnnot_SetURI(an, b"https://example.org")
    R.FPDFPage_CloseAnnot(an)
    R.FPDFPage_GenerateContent(pg)
    R.FPDF_ClosePage(pg)
    pdf.save(out_path)
    pdf.close()


# ------------------------------------------------------------------------------------------------ synthetic layers
SCRIPTS = {
    "latin": "The quick brown fox jumps over the lazy dog office fluent",
    "hindi": "हिन्दी भाषा में लिखा गया पाठ किताब पढ़ना",
    "bengali": "বাংলা ভাষায় লেখা একটি বাক্য",
    "arabic": "هذا نص عربي للاختبار فقط",
    "hebrew": "זהו טקסט בעברית לבדיקה",
    "thai": "ภาษาไทยเป็นภาษาที่สวยงาม",
    "math": "x = a + b \u2211 \u222b",
    "lig": "the o!ce sta! a#er e!ect o\u2063ce speci\u2063c re\u2063ect O!cer di#erent",
}


def synth_chars(rng, lines, drop_spaces=False):
    """A Chars from [(text, x, y, size, quarter, font, rtl, gap_scale)]: glyphs laid out along the line's direction
    (drop_spaces: a space leaves its gap but no character, so word breaks come from gaps alone)."""
    text, loose, tight, size, quarter, gen, weight, font, flags, origin, fill = [], [], [], [], [], [], [], [], [], [], []
    for (s, x, y, sz, q, fnt, rtl, gsc) in lines:
        adv = 0.55 * sz
        pos = 0.0
        glyphs = list(s)
        coords = []
        for c in glyphs:
            if c == "\u2063":   # a dropped glyph: its advance (half a letter, ~0.27 x the size), no character
                coords.append((pos, 0.0))
                pos += 0.5 * adv
                continue
            w = 0.0 if unicodedata.category(c).startswith("M") else (adv * gsc if c == " " else adv * rng.uniform(0.8, 1.1))
            coords.append((pos, w))
            pos += w if c != " " else adv * gsc
        total = pos
        for c, (p, w) in zip(glyphs, coords):
            if (drop_spaces and c == " ") or c == "\u2063":
                continue
            if rng.random() < 0.05:   # kerning / a stray backward step
                p += rng.uniform(-0.4, 0.4) * sz
            u = total - p - w if rtl else p
            jitter = rng.uniform(-0.03, 0.03) * sz if rng.random() < 0.9 else rng.uniform(-0.6, 0.6) * sz
            # in the text frame: u along, v across (down)
            t = (u, -0.7 * sz + jitter, u + max(w, 0.2 * sz), 0.05 * sz + jitter)
            lo = (u, -0.8 * sz, u + max(w, 0.2 * sz), 0.25 * sz)

            def to_page(b):
                u0, v0, u1, v1 = b
                if q == 0:
                    return [x + u0, y + v0, x + u1, y + v1]
                if q == 1:   # text runs down: along +y, up is +x
                    return [x - v1, y + u0, x - v0, y + u1]
                if q == 2:
                    return [x - u1, y - v1, x - u0, y - v0]
                return [x + v0, y - u1, x + v1, y - u0]
            text.append(c)
            tight.append(to_page(t)); loose.append(to_page(lo))
            size.append(sz); quarter.append(q); gen.append(c == " " and rng.random() < 0.5)
            weight.append(700 if rng.random() < 0.2 else 400); font.append(fnt); flags.append(0)
            origin.append([x + u, y] if q == 0 else [float("nan"), float("nan")]); fill.append(0)
        text.append("\r"); tight.append([0, 0, 0, 0]); loose.append([0, 0, 0, 0]); size.append(sz); quarter.append(q)
        gen.append(True); weight.append(400); font.append(fnt); flags.append(0); origin.append([float("nan")] * 2); fill.append(-1)
    return pdfpage.Chars(text=text, loose=np.array(loose, np.float32), tight=np.array(tight, np.float32),
                         size=np.array(size, np.float32), quarter=np.array(quarter, np.int8), generated=np.array(gen, bool),
                         weight=np.array(weight, np.int16), invisible=np.zeros(len(text), bool), font=font,
                         flags=np.array(flags, np.int32), origin=np.array(origin, np.float32).reshape(-1, 2),
                         fill=np.array(fill, np.int32))


def synthetic(rng, vocab):
    cases = []
    keys = list(SCRIPTS)
    fonts = ["NimbusRomNo9L-Regu", "CMMI10", "CMEX10", "Symbol", "Wingdings-Regular", "CMR10", "Mangal", "Arial"]
    for n in range(400):
        lines = []
        nl = rng.randint(1, 8)
        y = 40.0
        q = rng.choice([0, 0, 0, 1, 2, 3])
        if n % 5 == 4:   # interleaved lines: a caption half a line under body text (textlines._split_interleaved)
            sz = rng.choice([10.0, 12.0])
            for t in range(rng.randint(2, 3)):
                s = SCRIPTS["latin"][rng.randint(0, 20):][:rng.randint(12, 40)]
                lines.append((s, 20.0 + rng.uniform(0, 30), y + t * sz * rng.uniform(0.35, 0.55), sz * rng.choice([1.0, 1.0, 1.3]),
                              0, "NimbusRomNo9L-Regu", False, 1.0))
            nl = 0
        for _ in range(nl):
            k = rng.choice(keys)
            s = SCRIPTS[k]
            a = rng.randint(0, max(0, len(s) - 12))
            s = s[a:a + rng.randint(4, 30)]
            if rng.random() < 0.3:
                s = s.replace("f", "\x1c", 1).replace("ff", "\x1b")
            if rng.random() < 0.2:
                s = s + "\uf0b7\uf06c" if rng.random() < 0.5 else "\uf0a7 " + s
            if rng.random() < 0.15:
                s = s + "o\u00b4n"
            if rng.random() < 0.1:
                s = s + " \t\n\x0c "
            if rng.random() < 0.1:
                s = s + "\u2f08\u2ec4"
            sz = rng.choice([10.0, 12.0, 12.5, 24.0, 36.0])
            x = rng.uniform(10, 200)
            rtl = k in ("arabic", "hebrew")
            fnt = rng.choice(fonts) if rng.random() < 0.5 else ("Mangal" if k in ("hindi", "bengali") else "NimbusRomNo9L-Regu")
            lines.append((s, x, y, sz, q, fnt, rtl, rng.choice([1.0, 0.1, 2.0, rng.uniform(0.3, 0.8)])))
            y += sz * rng.choice([0.6, 1.2, 1.5, 3.0, rng.uniform(0.4, 1.0)])
        ch = synth_chars(rng, lines, drop_spaces=rng.random() < 0.4)
        if rng.random() < 0.2:
            for i in range(len(ch)):
                if rng.random() < 0.05:
                    ch.invisible[i] = True
        extra = {}
        if any(textlines._is_brahmic(t) for t in ch.text if len(t) == 1):   # _ink_artefact_spaces on a drawn page
            import base64
            T = ch.tight
            W, H = int(np.nanmax(T[:, 2])) + 20, int(np.nanmax(T[:, 3])) + 20
            if 0 < W < 4000 and 0 < H < 4000:
                gray = np.full((H, W), 255, np.uint8)
                for i, t in enumerate(ch.text):
                    if t.isspace() or rng.random() < 0.1:
                        continue
                    x0, y0, x1, y1 = (int(v) for v in T[i])
                    sh = rng.choice([0, 0, 1, 2])
                    gray[max(0, y0):max(0, y1), max(0, x0 + sh):max(0, x1 - sh + 1)] = rng.choice([0, 100, 170])
                for i in range(len(ch)):   # generated spaces between letters
                    if ch.text[i] == " " and rng.random() < 0.7:
                        ch.generated[i] = True
                extra["gray"] = dict(h=H, w=W, b64=base64.b64encode(gray.tobytes()).decode())
                extra["ink_sp_page"] = sorted(int(i) for i in pipeline._ink_artefact_spaces(ch, gray))
        case = dict(input=chars_json(ch), **extra)
        render.VOCAB = vocab
        tmp = copy_chars(ch)
        pipeline._cmex_delimiters(tmp)
        case["cmex"] = dict(text=[cp(t) for t in tmp.text], invisible=np.asarray(tmp.invisible).tolist(), tight=fl(tmp.tight), loose=fl(tmp.loose))
        case["overlay"] = [int(i) for i in pipeline.overlay_dups(ch)]
        tmp = copy_chars(ch)
        pipeline._layer_glyph_fixes(tmp)
        case["glyph_fixes"] = dict(text=[cp(t) for t in tmp.text], invisible=np.asarray(tmp.invisible).tolist(),
                                   absorbed=sorted(int(i) for i in getattr(tmp, "absorbed", ())))
        tmp = copy_chars(ch)
        pipeline._pua_symbols(tmp)
        case["pua"] = [cp(t) for t in tmp.text]
        tmp = copy_chars(ch)
        pipeline._ligature_codes(tmp)
        case["ligcodes"] = [cp(t) for t in tmp.text]
        vis = [i for i in range(len(ch)) if not ch.invisible[i] and not ch.text[i].isspace()]
        tmp = copy_chars(ch)
        case["reads_rightwards"] = bool(pipeline._reads_rightwards(tmp, vis))
        case["upright"] = int(pipeline._upright_turn(tmp, vis))
        case["upright_quarter"] = np.asarray(tmp.quarter).astype(int).tolist()
        case["side"] = int(pipeline._side_turn(ch, vis))
        if rng.random() < 0.5:   # artefact spaces as _ink_artefact_spaces would mark them
            ch.ink_sp = {i for i in range(len(ch)) if ch.text[i] == " " and rng.random() < 0.5}
            case["ink_sp"] = sorted(ch.ink_sp)
        keep = None
        if rng.random() < 0.3:
            keep = np.array([rng.random() < 0.9 for _ in range(len(ch))], bool)
            case["keep"] = keep.tolist()
        ws = textlines.words(ch, keep)
        case["words"] = [word_json(w) for w in ws]
        segs = textlines.segments(ws)
        case["segments"] = segs_json(segs)
        pipeline._dropped_ligatures(segs, ch)
        case["segments_lig"] = segs_json(segs)
        tmp = copy_chars(ch)
        pipeline._layer_glyph_fixes(tmp)
        case["words_fixed"] = [word_json(w) for w in textlines.words(tmp)]
        cases.append(case)
    return cases


def copy_chars(ch):
    import copy
    return copy.deepcopy(ch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "text"))
    ap.add_argument("--data", default=os.path.join(DOTNET, "tests", "data"))
    ap.add_argument("--models", default=(os.environ.get("NANO_MODELS") or os.path.join(DOTNET, "src", "NanoOcr.Models", "Models")))
    a = ap.parse_args()
    from myna_ocr.route import RoutedRecognizer
    lex = RoutedRecognizer(a.models, 1).main.lex
    vocab = Vocab(lex.set)
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    os.makedirs(os.path.join(a.out, "docs"))
    pdfs = sorted(os.path.join(a.data, f) for f in os.listdir(a.data) if f.endswith(".pdf"))
    objects_pdf(os.path.join(a.out, "docs", "objects.pdf"))
    pdfs.append(os.path.join(a.out, "docs", "objects.pdf"))
    for p in list(pdfs):
        if os.path.basename(p) in ("digital.pdf", "arxiv_math.pdf", "objects.pdf"):
            pdfs += rotated_variants(p, os.path.join(a.out, "docs"))
    for p in pdfs:
        dump_pdf(p, a.out, vocab)
    rng = random.Random(7)
    json.dump(synthetic(rng, vocab), open(os.path.join(a.out, "synthetic.json"), "w"))
    json.dump(sorted([cp(k), v] for k, v in vocab.q.items()), open(os.path.join(a.out, "vocab.json"), "w"))
    import math
    pts = []
    for _ in range(5000):   # math.hypot (CPython's vector_norm) and pdfpage._quarter on text-matrix-like directions
        ang = rng.uniform(0, 2 * math.pi) if rng.random() < 0.5 else rng.choice([0, 0.5, 1, 1.5]) * math.pi + rng.uniform(-0.2, 0.2)
        sc = 10 ** rng.uniform(-3, 3)
        x, y = sc * math.cos(ang) * rng.uniform(0.5, 2), sc * math.sin(ang)
        pts.append([x, y, math.hypot(x, y), pdfpage._quarter(x, y), math.degrees(math.atan2(y, x)) % 360.0])
    json.dump(pts, open(os.path.join(a.out, "math.json"), "w"))
    print(len(vocab.q), "vocabulary queries")


if __name__ == "__main__":
    main()
