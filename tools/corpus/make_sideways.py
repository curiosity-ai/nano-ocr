"""The synthetic page for the sideways fallback (tests/sideways/synth_sideways.png): an upright running head, a paragraph
and a footer and, between them, a ruled table printed a quarter turn counter-clockwise (its text reads bottom to top), the shape of a
landscape table in a portrait journal page. Rendered with FreeSans through Pillow, like make_pages.py.

  python tools/corpus/make_sideways.py OUT_DIR"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

SANS = "/usr/share/fonts/truetype/freefont/FreeSans.ttf"
BOLD = "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"
SERIF = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"
W, H = 1240, 1754   # A4 at 150 dpi


def main(out_dir):
    im = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(im)
    fs = ImageFont.truetype(SERIF, 26)
    d.text((140, 70), "Okafor and Lindqvist", font=fs, fill=0)
    d.text((W - 140, 70), "Page 14", font=fs, fill=0, anchor="ra")
    body = ["Table 3 below summarises the field trials. Each site was sown in spring, and the plots were harvested",
            "three times. The yields are means over the plots of a site; the last column compares the autumn harvest",
            "with the spring harvest. Sites in the west were irrigated in the summer of the second season, which is",
            "why their summer yields are higher than the regional trend would suggest. All other sites were rain-fed.",
            "Plot counts differ between sites because some plots were lost to flooding before the first harvest; the",
            "means are taken over the plots that were harvested all three times. Soil samples were taken at each site",
            "before sowing and after the last harvest, and the change in soil nitrogen is reported in the next section."]
    for i, line in enumerate(body):
        d.text((140, 150 + 40 * i), line, font=fs, fill=0)
    d.text((W // 2, H - 90), "Journal of Applied Field Studies. Author manuscript; available 2026 March 02.", font=fs, fill=0, anchor="ma")

    # the table, laid out on a landscape canvas, then turned a quarter counter-clockwise onto the page
    TW, TH = 1380, 960
    t = Image.new("L", (TW, TH), 255)
    td = ImageDraw.Draw(t)
    f = ImageFont.truetype(SANS, 25)
    fb = ImageFont.truetype(BOLD, 27)
    td.text((20, 10), "Table 3. Field trial results by site and season", font=fb, fill=0)
    rows = [["Site", "Region", "Plots", "Spring yield", "Summer yield", "Autumn yield", "Change"],
            ["Aldermoor", "North", "24", "3.42 t/ha", "4.10 t/ha", "3.95 t/ha", "+15%"],
            ["Brackenridge", "North", "18", "2.98 t/ha", "3.61 t/ha", "3.40 t/ha", "+14%"],
            ["Corran Vale", "West", "30", "4.05 t/ha", "4.72 t/ha", "4.51 t/ha", "+11%"],
            ["Dunmore", "West", "12", "3.10 t/ha", "3.32 t/ha", "3.28 t/ha", "+6%"],
            ["Eastwick", "South", "27", "3.77 t/ha", "4.48 t/ha", "4.20 t/ha", "+11%"],
            ["Fennhollow", "South", "21", "2.64 t/ha", "3.05 t/ha", "2.93 t/ha", "+11%"],
            ["Greystone", "East", "16", "3.95 t/ha", "4.30 t/ha", "4.12 t/ha", "+4%"],
            ["Harlow End", "East", "19", "3.21 t/ha", "3.88 t/ha", "3.70 t/ha", "+15%"],
            ["All sites", "", "167", "3.42 t/ha", "3.97 t/ha", "3.79 t/ha", "+11%"]]
    widths = [230, 150, 100, 220, 220, 220, 140]
    x0, y0, rh = 20, 80, 78
    for r, row in enumerate(rows):
        x = x0
        for c, txt in enumerate(row):
            td.text((x + 14, y0 + r * rh + 24), txt, font=fb if r == 0 else f, fill=0)
            x += widths[c]
    for r in range(len(rows) + 1):
        td.line([(x0, y0 + r * rh), (x0 + sum(widths), y0 + r * rh)], fill=0, width=2)
    x = x0
    for c in range(len(widths) + 1):
        td.line([(x, y0), (x, y0 + len(rows) * rh)], fill=0, width=2)
        x += widths[c] if c < len(widths) else 0
    td.text((20, y0 + len(rows) * rh + 20), "Yields are dry matter per hectare; change is autumn against spring.", font=f, fill=0)
    t = t.resize((int(TW * 0.8), int(TH * 0.8)), Image.LANCZOS)
    turned = t.rotate(90, expand=True)   # counter-clockwise: the table's text now reads bottom to top
    im.paste(turned, ((W - turned.width) // 2, 440))
    im.save(os.path.join(out_dir, "synth_sideways.png"))


if __name__ == "__main__":
    main(sys.argv[1])
