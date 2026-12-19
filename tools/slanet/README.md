# SLANet_plus table structure for Myna OCR: prototype

Prototype of adding PaddleOCR's **SLANet_plus** table-structure model (Apache-2.0, `PaddlePaddle/SLANet_plus` on Hugging
Face) to Myna OCR's table pass. NanoOCR still decides *whether* a block is a table, and its own OCR or text layer still
supplies the text. SLANet_plus supplies the structure: rows, columns, spans, and one box per cell. Nothing here changes
the normative Python (`myna_ocr/`). The hook patches `Converter` from outside.

These scripts are here and not in the nano-ocr repository because that is where the agent's worktree was. They need the
NanoOCR Python reference installed (`pip install -e nano-ocr`), `onnxruntime`, `opencv-python`, and `paddlepaddle` for the
parity checks.

**Ported.** The recommended configuration (NanoOCR's table blocks, no fragment merge, aligned matcher, empty rows dropped,
the gate) is in the C# library as `NanoOcrOptions.SlaNet` (`dotnet/src/NanoOcr/Tables/`), with `Loop` added to its ONNX
interpreter so the model ships as one file (`dotnet/src/NanoOcr.Models/SlaNet/`). `dotnet/tools/reference/dump_slanet.py`
runs this prototype to produce the C# tests' reference; the `grid` merge and its guard are not ported.

## Files

| File | What it does |
| --- | --- |
| `slanet.py` | SLANet_plus as PaddleX 3.x runs it: `ResizeByLong(488)` (cv2 linear, `round`), ImageNet normalisation on the BGR channels in order, a 488×488 zero pad, `TableLabelDecode` (merge_no_span_structure), PaddleX's `match_table_and_ocr` / `get_html_result`. Also adds a drift-tolerant matcher (`match_aligned`), `drop_empty_rows` and `reading_order`. Backends: onnxruntime (on the fixed export) or Paddle Inference (on the original model; oneDNN off, because Paddle 3.3's oneDNN executor rejects this graph). |
| `myna_slanet.py` | The hook. It wraps `Converter._blocks` to keep the frame image and `Converter._tables` to run SLANet on each block NanoOCR keeps as a table (crop padded by 0.5 median line heights). Merge modes: `none`, `stack` (NanoOCR's own `_stack_tables`), and `grid` (table fragments within 1.5 line heights in both axes, merged repeatedly; the union takes the segments inside it). `render` fills SLANet's cells with NanoOCR's OCR units (`seg` / `piece` / `word`). The `use_slanet` gate is there too. |
| `run_pages.py` | Runs NanoOCR with the hook over files. Writes NanoOCR's HTML and the SLANet variants, pickles each page and its SLANet output (`cache_<merge>_p<pad>/`), and records the timings. |
| `rerender.py` | Re-renders the cached pages with another matcher, unit or gate, without running NanoOCR again. |
| `teds_report.py` | Per-table TEDS, and TEDS-S with `--struct`, of output folders, computed with the OmniDocBench sample scorer's own `teds()` and table extraction. |
| `gate_study.py`, `oracle_regions.py` | Per-block features for a gate. The ceiling: SLANet on the *annotated* table regions, filled with NanoOCR's OCR. |
| `fix_onnx.py` | Makes the paddle2onnx export loadable by onnxruntime and leaves `Loop` as the only operator NanoOCR's interpreter lacks (details below). |
| `split_loop.py`, `run_split.py` | Splits the fixed graph at its `Loop` into `encoder` / `step` / `post` graphs and drives the loop from the caller. |
| `SlanetProbe/`, `probe_parity.py` | Runs the split graphs on **NanoOcr's own C# ONNX interpreter** (`-p:NanoOcrProject=.../NanoOcr.csproj`) and compares it with onnxruntime and Paddle Inference. |

## Making the ONNX model

```sh
# paddle2onnx 2.x has no wheel for Python 3.13: use a 3.12 environment
uv venv -p 3.12 p2o && uv pip install -p p2o/bin/python paddlepaddle paddle2onnx onnxruntime
p2o/bin/paddle2onnx --model_dir SLANet_plus --model_filename inference.json --params_filename inference.pdiparams \
    --save_file slanet_plus_raw.onnx --opset_version 17
python fix_onnx.py slanet_plus_raw.onnx slanet_plus.onnx          # what slanet.py loads (SLANET_ONNX overrides)
python split_loop.py slanet_plus.onnx split/                       # encoder.onnx, step.onnx, post.onnx, loop.json
```

`fix_onnx.py` makes three changes:

1. The `while` condition is declared rank 0 but computed as `[1]`, so onnxruntime refuses to load the model. Each
   condition, the outer one and the body's output, is reshaped to a scalar.
2. `Tile(x[1,k,1], [B,1,C])` becomes `Expand`. This is exact because every tiled axis of `x` has size 1.
3. `OneHot(idx, 50, [0,1])` becomes `Cast(Equal(Unsqueeze(idx,-1), Range(0,50)))`. This is also exact.

onnxruntime gives bit-identical outputs before and after changes 2 and 3. Against Paddle Inference on the original
model, the largest differences are 3e-6 in the boxes and 5e-5 in the probabilities, and the tokens are identical.

## Operators: what the C# interpreter needs

After `fix_onnx.py` the graph uses Add, And, ArgMax, BatchNormalization, Cast, Concat, Constant, Conv, Equal, Expand,
Gather, GlobalAveragePool, HardSigmoid, HardSwish, Identity, **If**, Less, **Loop**, MatMul, Min, Mul, Not, Range,
ReduceMax, ReduceMin, Relu, Reshape, Resize (nearest, asymmetric, floor), ScatterElements, Shape, Sigmoid, Slice,
Softmax, Split, Squeeze, Sub, Tanh, Transpose, Unsqueeze and Where.

NanoOcr.Onnx has all of them except **`Loop`**. Before the rewrites it was also missing `Tile` and `OneHot`. The
`Loop` has no trip count (`M` is empty), so the condition alone drives it. It carries 9 values, has no scan outputs and
contains one `If`. It runs at most 501 steps: `max_text_length` 500, plus one.

There are two ways to run it:

- **Add `Loop` to the interpreter.** Bind it like `ControlFlow.BindIf`: compile the body once, pass the outer values it
  reads as extra inputs, and feed each step's outputs `[1..]` back as the next step's carried inputs. Two details are
  easy to miss. First, a carried value changes rank after the first step: `full.30` starts as `[]` and becomes
  `[B, 50]`. Second, the condition arrives as a scalar bool.
- **Do not add it.** Use the split graphs and drive the loop in the caller, as `SlanetProbe` does. No change to
  `Onnx/` is needed. This route is measured below.

## Results (OmniDocBench 51-page sample, 17 annotated tables; the data stays local)

| | TEDS (17) |
| --- | --- |
| NanoOCR as shipped | 0.525 |
| + SLANet_plus on NanoOCR's table blocks, PaddleX matcher | 0.556 |
| + empty rows dropped, aligned matcher | 0.562 |
| + gate | 0.572 |
| NanoOCR + `grid` merge of table fragments, no SLANet | 0.579 |
| + SLANet, PaddleX matcher | 0.631 |
| + aligned matcher | 0.633 |
| **+ gate** | **0.644** |
| ceiling: SLANet on the annotated regions, NanoOCR's OCR | 0.744 (TEDS-S 0.864) |
| PaddleOCR-VL 1.6 | 0.902 |

These are measured with `teds_report.py`, the sample scorer's TEDS (best-matching predicted table per annotated table).
Three of the 17 tables score 0 in every variant because NanoOCR's layout finds no table on those pages. The gate keeps
NanoOCR's table when SLANet's table has more than 10 points more empty cells (handwriting), or fewer columns than a NanoOCR
table that looks complete (under 15% empty cells). The second rule also catches a regression on the corpus page
`digital.pdf`, where SLANet merges two of three columns.

On the whole page, with the same scorer, `grid` merging costs body-text word F1: 0.868 → 0.852. Nearly all of it is one
page, a vocabulary grid with no annotated table, which becomes two tables (F1 0.69 → 0). SLANet itself changes no text
outside tables. Without merging, every text metric is identical.

SLANet cost per table, warm runs on a shared 4-vCPU VM (load average about 2.5, so a rough figure):

| table | decoder steps | onnxruntime, 1 thread | onnxruntime, 4 threads | NanoOcr C#, 1 thread | NanoOcr C#, 4 threads |
| --- | --- | --- | --- | --- | --- |
| small | 51 | 51 ms | 23 ms | 115-125 ms | 107 ms |
| medium | 61 | 55 ms | 27 ms | 125 ms | 117 ms |
| large | 436 | 183 ms | 113 ms | 392 ms | 428 ms |
| largest (hits the 500-token limit) | 501 | 206 ms | 131 ms | 459 ms | 449 ms |

In C#, the encoder takes 75-85 ms and each decoder step about 0.75 ms. A step is about 80 small operators, so its cost
is per-operator overhead, and more threads do not help. ORT does the same step in about 0.3 ms.

## Held-out validation and the merge guard

`select_heldout.py` picks 40 OmniDocBench pages with tables that are not in the 51-page sample (65 annotated tables). It
stratifies by data source (4–5 pages each) and, within a source, by language. The gate thresholds stay frozen as above.

The merge guard (`run_pages.py --guard 3`) keeps a `grid` merge only when NanoOCR's own table pass reads the merged block as
3 or more columns. Two-column merges are where word lists and vocabulary grids end up; the colour-textbook page is the
example. It was tuned on the 51 sample pages only.

| | sample: TEDS (17) | body F1 | edit | held-out: TEDS (65) | body F1 | edit | allF1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NanoOCR as shipped | 0.525 | 0.868 | 0.411 | 0.473 | 0.875 | 0.444 | 0.902 |
| SLANet on NanoOCR's blocks (aligned matcher + gate) | 0.572 | 0.868 | 0.411 | 0.486 | 0.875 | 0.444 | 0.902 |
| grid merge, no guard, + SLANet + gate | 0.644 | 0.852 | 0.404 | 0.513 | 0.850 | 0.427 | 0.901 |
| **grid merge + guard 3, + SLANet + gate** | **0.644** | **0.866** | **0.400** | **0.505** | **0.856** | **0.414** | **0.901** |

On the held-out pages:

- SLANet gains far less than on the sample: +0.013 TEDS without merging, +0.032 with the guarded merge.
- Large wins on textbooks, PPT and reports: 0.16 → 0.83, 0.22 → 0.67, 0.45 → 0.73, 0.83 → 1.00.
- Large losses on magazines, newspapers and books. *The Economist*: 0.87 → 0.44, because a 679-word table hits the
  500-token limit and loses 17 rows. A newspaper table: 0.66 → 0.19, read as a single row. A book table: 0.86 → 0.60.
  The gate catches none of them.
- 13 of the 65 tables score 0 in every variant (NanoOCR finds no table).
- Even with the guard, the merge costs held-out body F1 0.875 → 0.856. One page's merge is right for the table (TEDS
  0.40 → 0.92) but takes annotated body text with it. On *The Economist*, two table blocks merge into one region
  spanning about 3,000 × 3,100 px.

Rejecting structures that reach the 500-token limit (`--gate trunc`) was tried after seeing these failures: sample
0.644 → 0.635, held-out 0.505 → 0.510. It does not help on both sets, so it is not in the gate.
