---
license: apache-2.0
library_name: onnx
pipeline_tag: image-to-text
tags:
- ocr
- document-parsing
- layout-analysis
- table-recognition
- math-ocr
- handwriting
- onnx
- cpu
language:
- multilingual
- en
- zh
- ja
- ko
- ru
- el
- ar
- he
- hi
- bn
- ta
- te
- kn
- ml
- gu
- pa
- mr
- ne
- or
- th
- lo
- km
- my
- am
- hy
- ka
- si
- fa
- ur
---

# Myna OCR 1.0.0

Myna is a document parser that runs on a CPU. It reads PDFs and images and returns HTML in reading order, with
layout labels, tables, and math as LaTeX. It is built from 21 small ONNX networks. Each has fewer than 1 million
weights, and together they store 11.0 million. It needs no GPU.

<p align="center"><a href="https://github.com/BevinV/myna-ocr/releases/download/v1.0.0/myna_hero.mp4"><img alt="Myna reading three pages: a scanned table from 1844, a born-digital math page (arXiv, CC0) and a handwritten affidavit from 1832. Left: the page with blocks in reading order. Right: the unedited output." src="assets/myna_hero.gif" width="640"></a></p>

<p align="center"><sub>Unedited Myna 1.0.0 output on a Wikisource scan (1844), arXiv:2612.29204 (CC0) and a US National Archives affidavit (1832). The pages were picked to show each feature; average accuracy is in the results below. Timings are single-thread CPU. Click for the full-resolution video.</sub></p>

**Try it in your browser:** [demo site](https://bevinv.github.io/myna-ocr/) (playground, results and write-up) or [Myna OCR on Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/myna-ocr)

## What it does

- **PDFs and scans.** Pages with a usable text layer are read from the layer. Scanned pages, images and broken
  layers are read by OCR. Mixed pages use both.
- **Layout.** Blocks are labelled as text, heading, list, caption, footnote, page furniture, figure, table or
  equation, and put in reading order.
- **Tables.** HTML tables with row and column spans and header rows.
- **Math.** Formulas from the text layer and from scans come out as LaTeX.
- **Scripts.** Latin, Cyrillic, Greek, Chinese, Japanese, Korean, Arabic, Hebrew, the Indic scripts, Thai, Lao,
  Khmer, Myanmar, Ethiopic, Armenian, Georgian and Sinhala, read by script-routed readers.
- **Handwriting.** A dedicated reader re-reads low-confidence lines.

## Networks

| File | Weights | Job |
|---|---:|---|
| det.onnx | 67,752 | text-line detector |
| refine.onnx | 60,598 | line geometry refinement |
| orient.onnx | 16,165 | page orientation |
| router.onnx, router6.onnx | 31,237 + 16,936 | script routing |
| rec_topk.onnx | 938,392 | main reader (Latin, Cyrillic, Greek and others) |
| rec_topk_C.onnx, rec_topk_C_k.onnx | 990,763 + 943,373 | Chinese / Japanese and Korean readers |
| rec_topk_W_*.onnx (4) | 938,261 to 947,644 each | readers for the other scripts |
| rec_topk_H.onnx | 812,762 | handwriting reader |
| wordgraph_mt.onnx | 588,632 | layout and reading order |
| order.onnx | 122,340 | block ordering |
| wordgraph_tab.onnx, tab.onnx | 516,452 + 359,026 | table structure |
| glyphtree_mt.onnx | 595,420 | math from PDF glyphs |
| formdet.onnx | 220,422 | formula detection on scans |
| mathenc.onnx, mathdec.onnx | 431,708 + 537,743 | formula reader for scans |
| **Total** | **11,014,887** | |

Plus a 25-weight logistic gate for inline math and a small tree model for strike-through and underline marks.

## Results

All numbers below were measured by us. Every system was scored with the same scorer, on the same pages. The
competitor rows reuse each system's stored predictions, graded with that benchmark version. The confidence
intervals come from a paired bootstrap by document or page.


<img alt="OmniParseBench headline vs stored network weights" src="assets/accuracy_vs_size_light.png" width="760">

<img alt="Myna 1.0.0, Indra OCR 1.2.0 and OCRia-nano 1.5.0 on three benchmarks" src="assets/benchmarks_light.png" width="760">

### OmniParseBench (v1.10.11 scorer, all 2,937 pages, 16,288 tests; higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Headline** | **83.0** | 78.2 | 78.3 |
| Text | **73.8** | 66.4 | 65.2 |
| Tables | **83.4** | 75.6 | 76.7 |
| Layout | 91.8 | 92.6 | **92.9** |

Paired, page bootstrap: Myna passes 1,028 more tests than Indra OCR (95% CI +830 to +1,231) and 1,062 more than
OCRia-nano (+857 to +1,275). The layout differences are not significant.

### olmOCR-Bench (official scorer; mean of the 7 splits, baseline split excluded; higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Headline (7 splits)** | **67.1** | 62.8 | 58.9 |
| arXiv math | **72.3** | 62.4 | 61.1 |
| Old scans, math | **39.5** | 29.5 | 0.0 |
| Tables | 76.1 | **76.8** | 75.8 |
| Old scans | **29.7** | 28.3 | 28.1 |
| Headers and footers | **89.7** | 89.5 | 88.4 |
| Multi-column | **78.4** | 76.2 | 76.8 |
| Long tiny text | **84.2** | 77.2 | 81.7 |

Paired headline difference: +4.3 points over Indra OCR (95% CI +2.7 to +6.0) and +8.3 over OCRia-nano (+6.4 to +10.3).

### OmniDocBench v1.5 (end-to-end; edit distance, lower is better; TEDS, higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| Text edit | 0.1608 | 0.1612 | 0.2013 |
| Text edit, English | **0.077** | 0.095 | 0.142 |
| Text edit, Chinese | 0.206 | **0.193** | 0.236 |
| Formula edit | **0.283** | 0.500 | 0.994 |
| Table TEDS | 0.517 | **0.531** | 0.254 |
| Table TEDS (structure) | **0.647** | 0.629 | 0.285 |
| Reading order edit | **0.112** | 0.154 | 0.144 |

Against Indra OCR, English text, formulas and reading order are significantly better; no row is significantly worse.
Against OCRia-nano, every row is significantly better except mixed-language text (0.420 vs 0.370, worse).

### ParseBench-2 (higher is better)

| | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---|---:|---:|---:|
| **Overall** | **63.7** | 59.1 | 63.1 |
| Text | 69.2 | 71.3 | **74.7** |
| Formatting | **86.6** | 77.1 | 84.6 |
| Tables | **68.7** | 63.1 | 67.7 |
| Charts | **4.7** | 3.1 | 3.5 |
| Layout | **75.0** | 66.0 | 74.2 |
| Forms | **77.8** | 73.7 | 74.0 |

Scored with the benchmark's own scorer; no paired confidence interval is available, so the 0.5-point overall lead over
OCRia-nano should be read as a tie.

### Speed

CPU only, one Intel i7-10700K (8 cores, 16 threads), 300 OmniParseBench pages, one single-threaded worker process per
column entry. Indra OCR and OCRia-nano were measured with the same script on the same machine in earlier sessions. Workers load their models and read one
warm-up page before the clock starts, so model loading is not included (pages per second, higher is better):

<img alt="Pages per second at 1, 4 and 8 workers" src="assets/speed_light.png" width="760">

| Workers | Myna 1.0.0 | Indra OCR 1.2.0 | OCRia-nano 1.5.0 |
|---:|---:|---:|---:|
| 1 | **1.61** | 1.04 | 0.68 |
| 4 | **5.26** | 2.45 | 2.18 |
| 8 | **6.76** | 2.38 | 2.71 |

## Known weak spots

- Handwriting is on par with Indra OCR on OmniParseBench, not ahead (16 fewer tests passed, not significant).
- On multilingual PDFs from FinePDFs, Indra OCR passes more tests (30 more, significant). Myna lacks some rare
  letters (for example the saltillo ꞌ), and some scripts (Thai, Myanmar, Ethiopic) have reading-order and labelling
  errors.
- On photographed documents (OmniParseBench docparsing_images), Indra OCR passes 19 more tests; on real document
  pages (realdoc_pages), OCRia-nano passes 22 more. Both are significant.
- On OmniDocBench mixed-language pages, OCRia-nano's text is closer to the reference (0.370 vs 0.420 edit distance).
  On Chinese text and table TEDS, Indra OCR is slightly ahead (not significant).
- On ParseBench-2 text, OCRia-nano scores higher (74.7 vs 69.2), mostly on scanned pages.
- Chinese tables are still behind English ones in cell text.

## Install and use

```bash
pip install myna-ocr huggingface_hub
hf download greasebird/myna-ocr --local-dir myna-models/
myna-ocr paper.pdf scan.png --models myna-models/ --out out/
```

Code: https://github.com/BevinV/myna-ocr

```python
from myna_ocr import Converter
conv = Converter("myna-models/", threads=1)
for index, page in conv.convert("paper.pdf"):
    print(page.html)
```

## Training data and licences

The training data and its licences are listed in [DATA.md](DATA.md), and the attributions are in [NOTICE](NOTICE). Research-only
datasets were used for evaluation only.

## Licence

Code and weights: [Apache License 2.0](LICENSE).
