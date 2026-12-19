"""Records what the OpenCV wheel (opencv-python-headless 4.14, the version myna_ocr runs on) computes for every cv2
function the C# Imaging/ ports, on corpus pages and on edge cases (sizes 1, odd sizes, borders, random data), into
tests/fixtures/imaging/<case>.npz.  The C# ImagingParityTests demand byte (or bit) equality with these.

Also records pipeline.read_image / _tiff_frames / _over_white / image_dpi on the corpus and on synthetic PNGs with an
alpha channel (written next to the fixtures as *.png).

  python tools/reference/dump_imaging.py [--out DIR]
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOTNET = os.path.normpath(os.path.join(HERE, "..", ".."))
cv2.setNumThreads(1)   # what Converter(threads=1) sets (pipeline.limit_threads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DOTNET, "tests", "fixtures", "imaging"))
    ap.add_argument("--data", default=os.path.join(DOTNET, "tests", "data"))
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20261218)
    from myna_ocr import pipeline as P

    def save(name, **arrays):
        np.savez_compressed(os.path.join(out, name + ".npz"), **arrays)

    pngs = sorted(f for f in os.listdir(a.data) if f.endswith(".png"))
    pages = {f: cv2.imread(os.path.join(a.data, f), cv2.IMREAD_GRAYSCALE) for f in pngs}

    # ---- reading: read_image / _tiff_frames / image_dpi on the corpus images
    for f in sorted(os.listdir(a.data)):
        p = os.path.join(a.data, f)
        if P.is_pdf(p):
            continue
        fr = P._tiff_frames(p)
        imgs = fr if fr else [P.read_image(p)]
        save("read_" + os.path.splitext(f)[0], dpi=np.float64(P.image_dpi(p)), n=np.int64(len(imgs)),
             **{f"page{k}": im for k, im in enumerate(imgs)})

    # synthetic PNGs with transparency: RGBA 8 / 16 bit, gray + alpha, opaque RGBA (-> plain gray read)
    from PIL import Image
    syn = {}
    h, w = 37, 53
    rgba8 = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    rgba8[..., 3][rng.random((h, w)) < 0.3] = 255
    cv2.imwrite(os.path.join(out, "alpha_rgba8.png"), rgba8)
    rgba16 = rng.integers(0, 65536, (h, w, 4), dtype=np.uint16)
    cv2.imwrite(os.path.join(out, "alpha_rgba16.png"), rgba16)
    la = rng.integers(0, 256, (h, w, 2), dtype=np.uint8)
    Image.fromarray(la, "LA").save(os.path.join(out, "alpha_la8.png"))
    opaque = rgba8.copy(); opaque[..., 3] = 255
    cv2.imwrite(os.path.join(out, "alpha_opaque.png"), opaque)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    cv2.imwrite(os.path.join(out, "color_rgb8.png"), rgb)
    Image.fromarray(rgb[..., ::-1]).save(os.path.join(out, "color_dpi.png"), dpi=(300, 300))
    for n in ("alpha_rgba8", "alpha_rgba16", "alpha_la8", "alpha_opaque", "color_rgb8", "color_dpi"):
        p = os.path.join(out, n + ".png")
        ow = P._over_white(p)
        syn[n] = dict(read=P.read_image(p), has_alpha=np.bool_(P._png_has_alpha(p)), over_white_none=np.bool_(ow is None),
                      dpi=np.float64(P.image_dpi(p)))
        save("png_" + n, **syn[n])
    # float BGR -> gray (IPP) at many widths
    for wd in list(range(1, 40)) + [127, 300]:
        bgr = (rng.random((3, wd, 3)) * rng.choice([1.0, 255.0, 65535.0])).astype(np.float32)
        save(f"bgr2gray_f32_w{wd}", src=bgr, dst=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    c3 = rng.integers(0, 256, (31, 45, 3), dtype=np.uint8)
    save("rgb2gray_u8", src=c3, rgb=cv2.cvtColor(c3, cv2.COLOR_RGB2GRAY), bgr=cv2.cvtColor(c3, cv2.COLOR_BGR2GRAY))

    # ---- resize uint8 (corpus pages at the sizes the pipeline asks for, and odd ones)
    for f, g in pages.items():
        H, W = g.shape
        stem = os.path.splitext(f)[0]
        s = min(1.0, 2000 / max(H, W))
        sizes = [(max(1, int(W * 1024 / max(H, W))), max(1, int(H * 1024 / max(H, W)))), (W // 3 + 1, H // 5 + 2),
                 (W * 2 // 3, H * 2 // 3), (W // 2, H // 2), (int(W * 1.37), int(H * 1.21))]
        if stem in ("page_skewed", "synth_table"):
            for i, (tw, th) in enumerate(sizes):
                save(f"resize_u8_{stem}_{i}", area=cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA),
                     linear=cv2.resize(g, (tw, th), interpolation=cv2.INTER_LINEAR), size=np.array([tw, th]))
    for i in range(40):
        h, w = rng.integers(1, 50, 2)
        g = rng.integers(0, 256, (h, w), dtype=np.uint8)
        tw, th = rng.integers(1, 90, 2)
        save(f"resize_u8_rand{i}", src=g, area=cv2.resize(g, (int(tw), int(th)), interpolation=cv2.INTER_AREA),
             linear=cv2.resize(g, (int(tw), int(th)), interpolation=cv2.INTER_LINEAR), size=np.array([tw, th]))

    # ---- resize float32 (crop / refine strips: ink 0..1)
    for i in range(80):
        h = int(rng.choice([1, 2, 3, 7, 13, 20, 31, 32, 33, 40, 47, 48, 49, 64, 95]))
        w = int(rng.integers(1, 400))
        x = rng.random((h, w)).astype(np.float32)
        if i % 3 == 0:
            x = np.clip(x * 1.5 - 0.25, 0, 1).astype(np.float32)
        th = int(rng.choice([32, 48, 41, 16, 1, 2, 64]))
        tw = int(max(1, round(w * th / max(h, 1)) + rng.integers(-2, 3)))
        save(f"resize_f32_{i}", src=x, area=cv2.resize(x, (tw, th), interpolation=cv2.INTER_AREA),
             linear=cv2.resize(x, (tw, th), interpolation=cv2.INTER_LINEAR), size=np.array([tw, th]))
    for (h, w, th, tw) in [(64, 64, 32, 32), (96, 300, 32, 100), (66, 10, 33, 5), (40, 40, 20, 20), (9, 9, 3, 3)]:
        x = rng.random((h, w)).astype(np.float32)
        save(f"resize_f32_int{h}x{w}", src=x, area=cv2.resize(x, (tw, th), interpolation=cv2.INTER_AREA),
             linear=cv2.resize(x, (tw, th), interpolation=cv2.INTER_LINEAR), size=np.array([tw, th]))

    # ---- remap uint8, linear, constant 255
    g = pages["page_skewed.png"]
    for i in range(25):
        rows, cols = int(rng.integers(1, 60)), int(rng.integers(1, 300))
        y0 = rng.uniform(-30, g.shape[0] + 30); x0 = rng.uniform(-30, g.shape[1] - 100)
        mapx = (x0 + np.arange(cols, dtype=np.float32)[None, :] + rng.normal(0, 0.3, (rows, cols))).astype(np.float32)
        mapy = (y0 + np.arange(rows, dtype=np.float32)[:, None] * rng.uniform(0.5, 1.5) + rng.normal(0, 2, (rows, cols))).astype(np.float32)
        save(f"remap_{i}", mapx=mapx, mapy=mapy,
             dst=cv2.remap(g, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255))
    small = rng.integers(0, 256, (5, 7), dtype=np.uint8)
    mapx = rng.uniform(-3, 9, (20, 30)).astype(np.float32); mapy = rng.uniform(-3, 7, (20, 30)).astype(np.float32)
    save("remap_small", src=small, mapx=mapx, mapy=mapy,
         dst=cv2.remap(small, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255))
    one = rng.integers(0, 256, (1, 1), dtype=np.uint8)
    save("remap_one", src=one, mapx=mapx, mapy=mapy,
         dst=cv2.remap(one, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255))

    # ---- threshold (Otsu), blur, compare / add / bitwise: rules._binary's pieces on corpus pages and random images
    imgs = {f"page_{os.path.splitext(f)[0]}": cv2.resize(g, (g.shape[1] * 2 // 3, g.shape[0] * 2 // 3), interpolation=cv2.INTER_AREA)
            for f, g in list(pages.items())[:4]}
    for i in range(12):
        h, w = rng.integers(1, 70, 2)
        imgs[f"rand{i}"] = np.clip(rng.normal(rng.integers(40, 220), rng.integers(1, 80), (h, w)), 0, 255).astype(np.uint8)
    for k, g in imgs.items():
        t, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t2, b2 = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        bl = cv2.blur(g, (31, 31))
        save(f"filter_{k}", src=g, otsu=np.float64(t), bin=b, otsu_inv=np.float64(t2), bin_inv=b2, blur31=bl,
             blur5=cv2.blur(g, (5, 3)), add20=cv2.add(g, 20), cmp_lt=cv2.compare(cv2.add(g, 20), bl, cv2.CMP_LT),
             cmp_s=cv2.compare(g, float(min(t, 160)), cv2.CMP_LT),
             median31=cv2.medianBlur(g, 31) if min(g.shape) > 0 else g, median3=cv2.medianBlur(g, 3), median5=cv2.medianBlur(g, 5),
             divide=cv2.divide(g, np.maximum(bl, 1), scale=255), bor=cv2.bitwise_or(b, bl), band=cv2.bitwise_and(b, bl),
             bnot=cv2.bitwise_not(bl))

    # ---- morphology and connected components on binary masks
    masks = {}
    for f, g in list(pages.items())[:5]:
        sm = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
        masks[os.path.splitext(f)[0]] = cv2.compare(sm, 160, cv2.CMP_LT)
    for i in range(20):
        h, w = rng.integers(1, 60, 2)
        masks[f"rand{i}"] = ((rng.random((h, w)) < rng.uniform(0.05, 0.7)) * 255).astype(np.uint8)
    for k, m in masks.items():
        arr = {"src": m}
        for (kw, kh) in [(31, 1), (1, 17), (3, 3), (4, 1), (1, 6), (2, 2), (12, 12), (1, 3)]:
            el = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
            arr[f"open_{kw}x{kh}"] = cv2.morphologyEx(m, cv2.MORPH_OPEN, el)
            arr[f"close_{kw}x{kh}"] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, el)
            arr[f"dilate_{kw}x{kh}"] = cv2.dilate(m, el)
            arr[f"erode_{kw}x{kh}"] = cv2.erode(m, el)
        for d in (1, 4):
            arr[f"up_{d}"] = cv2.dilate(m, np.ones((d + 1, 1), np.uint8), anchor=(0, d))
            arr[f"down_{d}"] = cv2.dilate(m, np.ones((d + 1, 1), np.uint8), anchor=(0, 0))
        for conn in (4, 8):
            n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=conn)
            n2, lab2 = cv2.connectedComponents(m, connectivity=conn)
            arr[f"cc{conn}_n"] = np.int64(n); arr[f"cc{conn}_labels"] = lab; arr[f"cc{conn}_stats"] = st
            arr[f"cc{conn}_centroids"] = cen; arr[f"cc{conn}_labels_plain"] = lab2
        save(f"morph_{k}", **arr)

    # ---- warpAffine (deskew) + getRotationMatrix2D
    for f in ("page_skewed.png", "page_math.png"):
        g = pages[f]
        H, W = g.shape
        for ang in (-2.35, 1.75):
            M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
            save(f"warp_{os.path.splitext(f)[0]}_{ang}", M=M, dst=cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    # getRotationMatrix2D over every angle _deskew can choose, at odd and even page centres
    grid = np.arange(-5.0, 5.01, 0.25)
    angs = sorted(set(grid.tolist()) | {float(f) for b in grid for f in np.arange(b - 0.25, b + 0.251, 0.05)} | {-2.35, 1.75, 33.3})
    cs = [(850.0, 1100.0), (620.5, 877.0), (1.5, 0.5)]
    save("rotmat", angles=np.array(angs), centres=np.array(cs),
         M=np.array([[cv2.getRotationMatrix2D(c, a_, 1.0) for c in cs] for a_ in angs]))
    # ---- JPEG read as gray: libjpeg's luminance plane (no colour conversion), islow IDCT, EXIF orientation.
    # Saturated colour strokes on a tinted background, where RGB -> gray would differ from the Y plane by many levels.
    jr = np.random.default_rng(20261219)
    def jpeg_page(h, w):
        im = np.zeros((h, w, 3), np.uint8)
        im[:] = jr.integers(150, 256, 3, dtype=np.uint8)
        for _ in range(max(1, h * w // 400)):
            y, x = int(jr.integers(0, h)), int(jr.integers(0, w))
            c = tuple(int(v) for v in jr.choice([0, 255], 3))
            cv2.line(im, (x, y), (x + int(jr.integers(-12, 13)), y + int(jr.integers(-3, 4))), c, int(jr.integers(1, 3)))
        return im
    jpegs = {}
    base = jpeg_page(61, 83)
    for q in (50, 90, 100):
        jpegs[f"cv_q{q}"] = (base, [cv2.IMWRITE_JPEG_QUALITY, q])
    for sf in ("411", "420", "422", "440", "444"):
        jpegs[f"cv_sf{sf}"] = (base, [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, getattr(cv2, f"IMWRITE_JPEG_SAMPLING_FACTOR_{sf}")])
    jpegs["cv_progressive"] = (base, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1, cv2.IMWRITE_JPEG_QUALITY, 85])
    jpegs["cv_restart"] = (base, [cv2.IMWRITE_JPEG_RST_INTERVAL, 3])
    jpegs["cv_progressive_restart"] = (base, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1, cv2.IMWRITE_JPEG_RST_INTERVAL, 2])
    jpegs["cv_gray"] = (cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), [cv2.IMWRITE_JPEG_QUALITY, 80])
    for (h, w) in ((1, 1), (9, 17), (16, 16), (33, 65)):
        jpegs[f"cv_size{h}x{w}"] = (jpeg_page(h, w), [cv2.IMWRITE_JPEG_QUALITY, 95])
    for n, (im, params) in jpegs.items():
        ok, buf = cv2.imencode(".jpg", im, params)
        open(os.path.join(out, f"jpeg_{n}.jpg"), "wb").write(buf.tobytes())
    rgb = Image.fromarray(base[..., ::-1].copy())
    rgb.save(os.path.join(out, "jpeg_pil_progressive420.jpg"), quality=70, progressive=True, subsampling=2)
    rgb.save(os.path.join(out, "jpeg_pil_optimize444.jpg"), quality=92, optimize=True, subsampling=0)
    for o in (2, 3, 5, 6, 8):
        ex = Image.Exif(); ex[0x0112] = o
        rgb.save(os.path.join(out, f"jpeg_pil_exif{o}.jpg"), quality=88, exif=ex.tobytes())
    for f in sorted(os.listdir(out)):
        if f.startswith("jpeg_") and f.endswith(".jpg"):
            save(f[:-4], read=P.read_image(os.path.join(out, f)))
    print("imaging fixtures:", len(os.listdir(out)))


if __name__ == "__main__":
    sys.exit(main())
