# Imaging: the OpenCV calls, byte-exact

Every `cv2` call `myna_ocr/` makes on the default path has a C# equivalent here that reproduces what the
`opencv-python-headless` **4.14** wheel computes, byte for byte (uint8) or bit for bit (float32). The wheel routes some
functions to Intel IPP (its HAL); where it does, the port reproduces IPP's arithmetic, found by testing hypotheses
against the wheel and pinned by the fixtures. IPP kernels are CPU-dispatched: the float paths below were pinned on an
AVX-512 machine (the reference's), where IPP uses fused multiply-adds.

`ImagingParityTests` compares each function with the wheel (`tools/reference/dump_imaging.py` writes
`tests/fixtures/imaging/`: corpus pages, sizes 1 and odd sizes, borders, random data).

| cv2 | C# | Path the wheel takes | Pinned by |
| --- | --- | --- | --- |
| `resize(u8, INTER_AREA)` | `Cv.Resize(GrayImage, w, h, Interpolation.Area)` | OpenCV (`resizeArea_`, `resizeAreaFast_`, linear with area coefficients when growing) | `ResizeUint8` |
| `resize(u8, INTER_LINEAR)` | `Cv.Resize(GrayImage, …, Linear)` | OpenCV fixed point (IPP refuses 8-bit linear as inexact); a 2× shrink becomes area | `ResizeUint8` |
| `resize(f32, INTER_LINEAR)` | `Cv.Resize(FloatImage, …, Linear)` | **IPP**: coordinate in double, clamped; `fma(t, b − a, a)`, rows first. A 1-pixel-high or -wide source takes OpenCV's generic path | `ResizeFloat32` |
| `resize(f32, INTER_AREA)` | `Cv.Resize(FloatImage, …, Area)` | OpenCV (`ResizeArea_Invoker<float>`, `resizeAreaFast_<float>` with its 4-lane 2×2 kernel) | `ResizeFloat32` |
| `remap(u8, f32 maps, INTER_LINEAR, BORDER_CONSTANT)` | `Cv.Remap` | OpenCV `RemapInvoker` + fixed-point `remapBilinear` (32-step table, 15-bit weights) | `Remap` |
| `warpAffine(u8, INTER_LINEAR, BORDER_REPLICATE)` | `Cv.WarpAffineReplicate`, `Cv.WarpAffineLinear` | OpenCV 4.14's fixed-point kernel (`AB_BITS = 10`, then `remap`), not OpenCV 5's float kernel that `CvWarp` (from PicoOCR) implements | `WarpAffine` |
| `getRotationMatrix2D` | `Cv.GetRotationMatrix2D` | OpenCV (`Point2f` centre, `angle·(π/180)`) | `RotationMatrix` (every angle `_deskew` can pick) |
| `morphologyEx(OPEN/CLOSE)`, `erode`, `dilate` (rect, any anchor) | `Cv.MorphologyEx`, `Cv.Erode`, `Cv.Dilate` | OpenCV (exact min/max; the default border never wins) | `MorphologyAndConnectedComponents` |
| `getStructuringElement(MORPH_RECT, (w, h))`, `np.ones((h, w))` | the `(kw, kh)` arguments | — | — |
| `threshold(u8, BINARY / BINARY_INV [+ OTSU])` | `Cv.Threshold` (`Cv.OtsuThreshold`) | IPP's Otsu gives OpenCV's `getThreshVal_Otsu` value on every case tried | `ThresholdBlurArithmetic` |
| `blur(u8, (k, k))` | `Cv.Blur` | OpenCV box filter (IPP's is compiled out): float rounding on SIMD columns, double on the scalar tail | `ThresholdBlurArithmetic` |
| `medianBlur(u8, k)` | `Cv.MedianBlur` | OpenCV (exact median, replicated border) | `ThresholdBlurArithmetic` |
| `compare(…, CMP_LT)`, `add(u8, scalar)`, `bitwise_or/and/not`, `divide(u8, u8, scale)` | `Cv.CompareLess`, `Cv.Add`, `Cv.BitwiseOr/And/Not`, `Cv.Divide` | OpenCV (`divide`: float `scale·a / b`, rounded half to even) | `ThresholdBlurArithmetic` |
| `connectedComponents`, `connectedComponentsWithStats` (4 and 8) | `Cv.ConnectedComponents`, `Cv.ConnectedComponentsWithStats` | OpenCV: label order is pixel raster order for 4-connectivity and **2×2-block raster order** for 8 (Spaghetti) | `MorphologyAndConnectedComponents` (labels, stats, centroids) |
| `cvtColor(u8, RGB2GRAY / BGR2GRAY)` | `Cv.CvtColorToGray` | OpenCV 15-bit (9798, 19235, 3735) | `ColorConversion` |
| `cvtColor(f32, BGR2GRAY)` | `ImageReader.BgrToGrayFloat` | **IPP** `ColorToGray_32f`: two fma orders, by column position | `ColorConversion` (every width 1..39, 127, 300) |
| `imread(IMREAD_GRAYSCALE)` | `ImageIO.Decode`, `Cv.ImreadGrayscale` | libpng's rgb_to_gray for PNG; `TiffDecoder` for TIFF; `JpegDecoder` (libjpeg's Y plane) for JPEG | `ReadImage` (corpus) |
| `imread(IMREAD_UNCHANGED)` (PNG with alpha) | `PngDecoder` (raw samples, 8/16-bit) | — | `ReadImage` (RGBA 8/16, gray + alpha, opaque) |

`pipeline.py`'s readers are `ImageReader.ReadImage` (`read_image`), `OverWhite` (`_over_white`), `TiffFrames`
(`_tiff_frames`), `PngHasAlpha` (`_png_has_alpha`) and `ImageDpi` (`image_dpi`).

Not ported (not on the default path, or not image maths): `cv2.imencode` / `imwrite` (JPEG figures and overlays in
`export.py` / `cli.py`), `cv2.rectangle` / `putText` (the debug overlay), the `mathscan.py` calls (needs `mathdet.onnx`,
absent from the release folder).

JPEG: `JpegDecoder` decodes the luminance plane itself (Huffman sequential and progressive, libjpeg's `jpeg_idct_islow`,
EXIF orientation), which is what OpenCV gets by asking libjpeg for `JCS_GRAYSCALE`; decoding to RGB and weighting the
channels differs by up to ~30 levels on saturated colours. Byte-exact on the synthetic `jpeg_*` fixtures and on 51 real
colour scans. Files it does not take (arithmetic coding, 12-bit, RGB/CMYK colour, a progressive file whose luminance is
not fully refined) still go through SkiaSharp. Known limits: a 16-bit PNG read as gray, and GIF/ICO (Pillow's path) are not
pinned by fixtures. None occurs in the corpus.
