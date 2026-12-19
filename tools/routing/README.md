# Routing with NanoOCR as the first reader

Where each kind of page should be read once NanoOCR replaces PicoOCR as the engine every page goes through first
(Curiosity Mosaik's OCR, `OCRExtractor.PicoOCR.cs`, routes PicoOCR → Florence-2 / PaddleOCR-VL with PicoOCR's page-type
model; the routes came from curiosity-ai/mosaik#2434). What this directory produced, and what NanoOCR now encodes:

- `PageRouting` (`src/NanoOcr/Routing/PageRouting.cs`): category → recommended engine (`OcrEngine`) and whether
  SLANet matters for it.
- `PageClassifierOptions.Default` recalibrated on NanoOCR's readings, a new `PageCategory.DocumentPhoto`, and
  `PageSignals.HandwritingShare` (measured, not used by the rules).
- The page-type model was **not** retrained (below).

Everything was measured on one 4-vCPU VM (Xeon @ 2.1 GHz, shared, so times are rough), engines one after another.
The data stays local: IAM, FUNSD, RVL-CDIP and OmniDocBench are licensed for research only.

## The benchmark

Word F1 is the bag-of-words F1 over lower-cased words of three or more characters (or any non-ASCII word); CER is
edit distance over the truth's length (reading order counts) — the definitions of the corpus bench's `score.py`, the
same for every engine. Seconds are the engine alone, median per image: NanoOCR from `nano-ocr bench` (one page at a time,
4 threads); Florence-2 from the harness in `florence/` (the `Florence2` NuGet package as Mosaik calls it:
`OCR_WITH_REGION`, regions joined in order, 4 intra-op threads); PaddleOCR-VL from `paddleocr-sharp parse
--quantization int8-compute` (its per-page time). PicoOCR's figure is its CLI's wall time over the set divided by the
pages (it reads several at once), so it is not comparable with the others.

| set | NanoOCR | PicoOCR | Florence-2 | PaddleOCR-VL |
| --- | --- | --- | --- | --- |
| printed pages (corpus bench: arXiv, prose, scripts; 23) | **0.944** · 0.5 s | 0.864 | 0.475 · 34 s | **0.944** · 28 s |
| OmniDocBench sample (51), all-content F1 | 0.906 · 1.1 s | 0.880 | — | **0.942** · 49 s |
| OmniDocBench pages with tables (English, 24, 44 tables): all-content F1 | **0.948** · 1.6 s | 0.932 | — | 0.930 · 65 s |
| the same: table TEDS | 0.435 (SLANet 0.439) | 0.452 | — | **0.951** |
| forms, FUNSD test (20) | **0.886** · 0.4 s | 0.861 | 0.615 · 18 s | 0.877 · 36 s |
| handwritten pages, 8 IAM test lines each (6) | 0.373 · 0.4 s | 0.120 | 0.396 · 10 s | **0.859** · 34 s |
| handwritten lines, IAM test (30): CER | 0.199 | 0.448 | 0.966¹ | **0.069** · 5.7 s |
| receipt photos, CORD test (20) | 0.636 · 1.0 s | 0.749 | 0.749 · 7 s | **0.890** · 14 s |
| scene photos, Total-Text test (30) | 0.141 · 0.7 s | 0.136 | **0.662** · 3.6 s | 0.185 · 2.8 s |

¹ `OCR_WITH_REGION` on a raw 20:1 line reads nothing, as #2434 found; lines are not a page Mosaik routes.

Against #2434 two things moved besides NanoOCR: PaddleOCR-VL now reads receipts well (0.890 where #2434 had 0.19), and on
printed pages NanoOCR equals it.

## The routing table

| category | engine | why |
| --- | --- | --- |
| `PrintedText` | NanoOCR | 0.944 = PaddleOCR-VL, 50× faster |
| `TableOrComplex` | NanoOCR, `SlaNet` on | words as good or better (FUNSD 0.886 / 0.877; pages with tables 0.948 / 0.930) at a fiftieth of the time. PaddleOCR-VL's table structure is far better (TEDS 0.95 / 0.44); `PageRouting.Recommend(…, preferTableStructure: true)` sends table pages to it |
| `Handwritten` | PaddleOCR-VL | 0.859 against 0.373: earns its 34 s |
| `Mixed` | PaddleOCR-VL | pages NanoOCR read with confidence < 0.85: on OmniDocBench they read ~0.6 with NanoOCR and ~0.97 with PaddleOCR-VL; above 0.9 the two are equal |
| `DocumentPhoto` (new) | PaddleOCR-VL | a photo the model calls photo with ≥ 10 lines NanoOCR read at ≥ 0.7: receipts 0.890 against Florence-2's 0.749 at twice its time |
| `Photo` | Florence-2 | scenes 0.662 against 0.185 / 0.141 |

SLANet costs ~0.1 s per table and nothing on pages without one, so the reader simply keeps it on (`NanoOcrOptions.SlaNet`);
it moves TEDS little (0.435 → 0.439 here, 0.545 → 0.585 on the 51-page sample).

**End to end** (`policy.py`): every page read by NanoOCR, then handed on; F1 against the truth and NanoOCR's time plus the
routed engine's. 174 pages (the sets above minus lines):

| | printed | ODB 51 | FUNSD | ODB tables | IAM pages | CORD | Total-Text | mean F1 | mean s/page |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NanoOCR only | 0.944 | 0.906 | 0.886 | 0.948 | 0.373 | 0.636 | 0.141 | 0.691 | 1.0 |
| PaddleOCR-VL only | 0.944 | 0.942 | 0.877 | 0.930 | 0.859 | 0.890 | 0.185 | 0.804 | 41.0 |
| PicoOCR + its routes and checks (Mosaik today) | 0.864 | 0.909 | 0.877 | 0.929 | 0.859 | 0.749 | 0.662 | 0.836 | 21.1 |
| NanoOCR + the new table, PicoOCR's checks | 0.944 | 0.893 | 0.886 | 0.948 | 0.859 | 0.749 | 0.662 | 0.849 | 11.1 |
| **NanoOCR + the new table, recalibrated (shipped)** | 0.944 | **0.971** | 0.886 | 0.948 | 0.859 | 0.831 | 0.656 | **0.871** | **10.3** |
| the same, `preferTableStructure` | 0.944 | 0.965 | 0.877 | 0.933 | 0.859 | 0.831 | 0.656 | 0.867 | 21.0 |

(`preferTableStructure` raises the routed TEDS of the 51-page sample from 0.649 to 0.852.)

`preferTableStructure` is all or nothing. `tools/tables/README.md` fits a per-table confidence (`TableEscalation`, from
`NanoOcrOptions.TableQuality`) that re-reads only the pages whose tables NanoOCR likely got wrong or missed:
`PageRouting.Recommend(page, TableEscalationOptions.Default)`.

## Recalibrating the classifier

The page-type model's verdict is checked against NanoOCR's reading (`PageClassifier.FromModel`). What changed, and on what:

| option | PicoOCR's | now | chosen on |
| --- | --- | --- | --- |
| `ModelConfidence` | 0.4 | 0.4 | held-out pages, half A (0.3-0.6 tried) |
| `UnsureUsesReading` (new) | — | on: an unsure printed/table verdict on a page NanoOCR read well stays with NanoOCR | half A (0.829 → 0.839 on A, 0.827 → 0.843 on B) |
| `PrintedConfidence` / `PrintedUnreadShare` | 0.85 / 0.35 | 0.85 / 0.35 | the ground-truth pages (0.75-0.9 tried; 0.88+ starts sending FUNSD forms on) |
| `CheckTableReading` (new) | printed only | tables too | ground-truth pages: ODB 51 routed F1 0.946 → 0.971 |
| `DocumentPhotoLines` / `DocumentPhotoConfidence` (new) | — | 10 / 0.7 | ground-truth photos (full resolution) and half A |
| `PhotoPrintedConfidence` (new) | — | 0.95: a "photo" read that confidently over 10+ lines is print (colour newspapers, slides) | ground-truth pages (ODB: Florence-2 reads those at a fraction) |

The reading-only rules (no model) keep PicoOCR's thresholds.

**Pages reaching the engine of their class**, the 610 held-out pages of PicoOCR's `tools/pagetype/build_eval.py`
(RVL-CDIP 325, IAM pages 20, photos 240), `nano-ocr classify` replayed by `route_sim.py`, under the new table (printed and
table → NanoOCR, handwritten → PaddleOCR-VL, scenes → Florence-2, CORD receipts → PaddleOCR-VL). Split by source into two
halves (seed 0): options tuned on A, reported on B.

| | half A | half B (held out) | all 610 |
| --- | --- | --- | --- |
| PicoOCR's checks | 0.829 | 0.814 | 0.821 |
| recalibrated (measured with the shipped C#; the replay gives 0.839 / 0.843 / 0.841, one page sits on 0.85) | 0.836 | **0.843** | 0.839 |

The figure understates the change in two ways. It counts every low-confidence printed or table page sent to PaddleOCR-VL
as a miss, though those are exactly the pages where PaddleOCR-VL reads better (the end-to-end table above); and the eval's
photos are 1024-pixel grayscale thumbnails, on which NanoOCR finds fewer lines, so only 14 of the 30 CORD receipts in half B
qualify as document photos (14 of 20 at full resolution). Under the old routing table (PicoOCR's README figure, 83.1%
with PicoOCR's readings), the same pages with NanoOCR's readings and PicoOCR's checks reach 85.7%.

What the model still gets wrong, routed: of the 200 RVL printed pages, 20 go to PaddleOCR-VL (7 the model calls
handwritten, 12 read with low confidence, 1 a document photo) and 1 to Florence-2; of 125 RVL table pages, 35 go to
PaddleOCR-VL (20 the model calls handwritten: forms filled in by hand; 15 read with low confidence); no handwritten page
and no scene photo goes to NanoOCR.

## Why the page-type model was not retrained

The new table makes its main confusion free: 57 of the 200 RVL printed pages are called tables (and 10 tables printed),
and both now go to NanoOCR. What is left costs little — 7 printed pages called handwritten (PaddleOCR-VL's time, not
accuracy), 1 called a photo — and the one distinction the table needed that the model lacks, a receipt or photographed
page against a scene, is drawn from NanoOCR's reading (`DocumentPhoto`) and lifts CORD from 0.749 to 0.831 at no model
cost. A fifth class trained for it would have to beat a rule that already captures most of the gain, on training data
(photographed documents under a permissive licence) that the recipe does not have.

## Reproducing

```shell
python make_sets.py work/sets/                       # IAM lines/pages, CORD, Total-Text, FUNSD (with truth)
python pico/tools/pagetype/build_eval.py work/eval/
# work/sets/printed: the corpus bench pages and truth; work/odbt: 24 English OmniDocBench table pages + sample.json
dotnet build florence -c Release                     # the Florence-2 harness
cd work && MYNA=... NANO=... PADDLE=... FLORENCE=... MODELS=... FLORENCE_MODELS=... ODB=... ../run_engines.sh
ROUTING_WORK=. python ../score_sets.py               # the benchmark table; writes log/sets_pages.tsv
# per-page OmniDocBench F1/TEDS: directories named after the engine (myna, myna_slanet, paddle, nano, florence)
ODB_SCORER=<dir of score_odb.py> python ../odb_pages.py <odb dir> cmp/odb51/* > log/odb_pages_odb51.tsv
python ../route_sim.py log/classify_myna.tsv eval/   # engine of class, before and after, half B
python ../tune.py 0.85 0.35 1                        # the grid on half A
ROUTING_WORK=. python ../sweep.py                    # the low-confidence check over the ground-truth pages
```
