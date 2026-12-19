"""Synthetic test pages for the parity corpus (tests/data/synth_*.png): scripts the other pages do not cover, a ruled
table and a page with a scanned-looking display formula. Rendered with system fonts (FreeSerif / FreeSans, WenQuanYi
Zen Hei, DejaVu) through Pillow with libraqm shaping; deterministic for a given font set.

  python tools/corpus/make_pages.py OUT_DIR"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FREE = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"
FREESANS = "/usr/share/fonts/truetype/freefont/FreeSans.ttf"
WQY = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
DEJAVU = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
W, H = 1240, 1754   # A4 at 150 dpi


def page(lines, font, size, out, rtl=False, title=None, title_font=None):
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    y = 120
    if title:
        f = ImageFont.truetype(title_font or font, int(size * 1.6))
        d.text((W - 120 if rtl else 120, y), title, font=f, fill=0, anchor="ra" if rtl else "la",
               direction="rtl" if rtl else None)
        y += int(size * 3.2)
    f = ImageFont.truetype(font, size)
    for t in lines:
        if not t:
            y += size; continue
        d.text((W - 120 if rtl else 120, y), t, font=f, fill=0, anchor="ra" if rtl else "la", direction="rtl" if rtl else None)
        y += int(size * 1.7)
    im.save(out)


def table(out):
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FREESANS, 26)
    fb = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSansBold.ttf", 34)
    d.text((120, 110), "Quarterly results by region", font=fb, fill=0)
    d.text((120, 180), "The table below lists revenue and margin for each region and quarter.", font=f, fill=0)
    rows = [["Region", "Q1", "Q2", "Q3", "Q4", "Margin"], ["North", "12.4", "13.1", "12.9", "14.2", "18%"],
            ["South", "9.8", "10.2", "11.0", "11.6", "15%"], ["East", "15.1", "15.0", "16.3", "17.9", "21%"],
            ["West", "7.2", "7.9", "8.4", "9.0", "12%"], ["Total", "44.5", "46.2", "48.6", "52.7", "17%"]]
    x0, y0, cw, rh = 120, 260, 166, 60
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            d.text((x0 + c * cw + 14, y0 + r * rh + 16), t, font=fb if r == 0 else f, fill=0)
    for r in range(len(rows) + 1):
        d.line([(x0, y0 + r * rh), (x0 + 6 * cw, y0 + r * rh)], fill=0, width=2)
    for c in range(7):
        d.line([(x0 + c * cw, y0), (x0 + c * cw, y0 + len(rows) * rh)], fill=0, width=2)
    y = y0 + len(rows) * rh + 60
    for t in ["Figures are in millions of euros. Margins are operating margins after allocation",
              "of central costs. The East region includes the acquisition completed in the third quarter."]:
        d.text((120, y), t, font=f, fill=0); y += 44
    im.save(out)


def formula(out):
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(DEJAVU, 26)
    y = 140
    for t in ["The energy of the system is the sum of its kinetic and potential terms, and for a",
              "harmonic oscillator of mass m and angular frequency ω it is given by"]:
        d.text((120, y), t, font=f, fill=0); y += 46
    fm = ImageFont.truetype(DEJAVU, 34)
    d.text((360, y + 30), "E = p² / 2m + ½ m ω² x²", font=fm, fill=0)
    y += 140
    for t in ["where p is the momentum and x the displacement. Integrating over one period gives",
              "the action J = ∮ p dx = 2π E / ω, which is an adiabatic invariant of the motion."]:
        d.text((120, y), t, font=f, fill=0); y += 46
    a = np.asarray(im).astype(np.float32)
    rng = np.random.default_rng(7)
    a = np.clip(a + rng.normal(0, 9, a.shape), 0, 255).astype(np.uint8)   # scanner noise
    Image.fromarray(a).rotate(0.6, fillcolor=255, resample=Image.BILINEAR).save(out)


def main(o):
    os.makedirs(o, exist_ok=True)
    page(["한국어 문서 인식 시험 페이지입니다.", "이 문장은 광학 문자 인식 엔진이 한글을 읽는지 확인합니다.",
          "표와 그림이 없는 간단한 본문입니다.", "", "두 번째 단락은 숫자 2026년 12월과 영어 OCR을 섞어 씁니다."],
         WQY, 34, f"{o}/synth_korean.png", title="문서 인식", title_font=WQY)
    page(["هذه صفحة اختبار للتعرف الضوئي على الحروف.", "يقرأ المحرك النص العربي من اليمين إلى اليسار.",
          "تحتوي الصفحة على فقرتين قصيرتين.", "", "الفقرة الثانية تذكر السنة ٢٠٢٦ وكلمة OCR."],
         FREE, 36, f"{o}/synth_arabic.png", rtl=True, title="اختبار القراءة")
    page(["यह प्रकाशिक अक्षर पहचान के लिए एक परीक्षण पृष्ठ है।", "इंजन देवनागरी लिपि को बाएँ से दाएँ पढ़ता है।",
          "", "दूसरे अनुच्छेद में संख्या 2026 और शब्द OCR है।"], FREE, 36, f"{o}/synth_hindi.png", title="पढ़ने की परीक्षा")
    page(["Это тестовая страница для оптического распознавания.", "Движок читает кириллицу слева направо.",
          "Η μηχανή διαβάζει επίσης ελληνικό κείμενο.", "", "Второй абзац содержит число 2026 и слово OCR."],
         FREE, 34, f"{o}/synth_cyrillic_greek.png", title="Проверка чтения")
    table(f"{o}/synth_table.png")
    formula(f"{o}/synth_formula.png")


if __name__ == "__main__":
    main(sys.argv[1])
