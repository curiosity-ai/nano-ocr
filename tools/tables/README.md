# Which tables PaddleOCR-VL should re-read: a confidence score for NanoOCR's tables

Routing keeps table and form pages with NanoOCR (its words are as good as PaddleOCR-VL's at a fiftieth of the time,
`tools/routing/README.md`), but NanoOCR's table *structure* is much worse on average (TEDS ~0.44-0.59 against PaddleOCR-VL's
~0.90-0.95). `PageRouting.Recommend(c, preferTableStructure: true)` sends every `TableOrComplex` page to PaddleOCR-VL. This
directory fits a per-table score from what NanoOCR already computes, so that only the tables likely to be wrong are re-read:
`NanoOcrOptions.TableQuality` records the signals, `TableEscalation` scores them, `PageRouting.Recommend(page, tables)`
acts on them.

The data is OmniDocBench (research only): everything here was measured locally, and neither the data, the engines'
outputs nor the per-table rows are committed. Only the code and the aggregate figures below are.

## Files

| File | What it does |
| --- | --- |
| `table_rows.py` | One row per NanoOCR table and one per page: the signals (from `nano-ocr --slanet --tables --classify`), and the TEDS of each annotated table against NanoOCR's tables and PaddleOCR-VL's (the OmniDocBench sample scorer's `teds()`), matched as the scorer matches them. An annotated table belongs to the NanoOCR table it matches best; its *gain* is PaddleOCR-VL's TEDS less NanoOCR's. Annotated tables no NanoOCR table matches are *missed* and go on the page row. |
| `fit.py` | Univariate AUCs, the models (one-stage with forward selection, or the two-stage model that ships), leave-one-page-out or train → test, and the cost/quality curve of the page policy. |
| `crops.py`, `region_rows.py` | PaddleOCR-VL on each NanoOCR table's crop instead of the page: what re-reading only the regions costs and recovers. |

```sh
nano-ocr IMAGES --slanet --tables --classify --md --out myna/<set> 2> log_<set>.txt     # NanoOCR, signals in <stem>.tables.json
paddleocr-sharp parse --quantization int8-compute --output-dir paddle/<set> IMAGES > paddle_<set>.log
ODB_SCORER=<dir of score_odb.py> python table_rows.py <set> sample.json myna/<set> log_<set>.txt paddle/<set> paddle_<set>.log > rows_<set>.tsv
python fit.py rows_*.tsv --real t_area,t_multirow --bad t_final_empty,t_final_spans \
    --missed p_uncovered_grid_share,p_tab_lines_out_share,p_type_table --routed [--train odb51,odbt --test heldout]
```

## The data

The three OmniDocBench sets of the routing and SLANet work, 115 pages, disjoint: the 51-page sample, the 24 English table
pages of `tools/routing`, and the 40 held-out table pages of `tools/slanet` (PaddleOCR-VL 1.6, `int8-compute`, read for
this). NanoOCR read them with SLANet on, as routing recommends for tables.

| | pages | annotated tables | NanoOCR TEDS | PaddleOCR-VL TEDS | PaddleOCR-VL s/page |
| --- | --- | --- | --- | --- | --- |
| sample | 51 | 17 | 0.585 | 0.902 | 77 |
| English table pages | 24 | 44 | 0.439 | 0.951 | 73 |
| held-out table pages | 40 | 65 | 0.487 | 0.930 | 73 |

(PaddleOCR-VL's seconds are its own log's, on a 4-vCPU VM shared with other work: rough.) NanoOCR wrote 137 tables; 84 hold
an annotated table and 53 hold none (mostly one-row "tables" and small grids an annotator would not call a table). Of the
126 annotated tables, 21 have no NanoOCR table at all: the layout did not find them (13 pages, every one without any NanoOCR
table). On the 94 pages routing keeps with NanoOCR (the others are handwritten, mixed or document photos and go to
PaddleOCR-VL anyway), PaddleOCR-VL would add 49 TEDS points over 113 annotated tables: 34 on tables NanoOCR found, 15 on
tables it missed. Of the 84 real tables, 56 gain more than 0.1; the median gain is 0.20.

## The signals

`TableEvidence`, per table block (all of them already computed by the pipeline; recording them runs no model):
recognition confidence of its lines; WordGraph's table probability and label margin; the table pass's same-cell / row /
column edge ambiguity after the TabNet blend; NanoOCR's own structure (rows, columns, cells, empty cells, spans, ragged
rows); SLANet's (tokens, truncation, token probabilities, its structure filled with NanoOCR's text, whether the gate kept
it) and the two structures' agreement; the final structure; area, width, height; adjacent table fragments, adjacent text
blocks, table-labelled lines outside; ruling lines across it, and whether it sits in a ruled grid. `PageTableEvidence`,
per page: ruled grids no table block covers, long rules outside tables, lines WordGraph calls table outside table blocks,
and (with `ClassifyPages`) the page-type model's table probability.

What separates, as single-signal AUCs over the 137 tables:

| question | best signals (AUC) |
| --- | --- |
| is it a table at all (84 against 53) | cells 0.87, horizontal rules 0.86, lines 0.85, area 0.84, WordGraph table probability 0.84, column ambiguity 0.16 |
| if so, does PaddleOCR-VL gain > 0.1 (56 against 28) | empty cells 0.82 (SLANet's 0.81, NanoOCR's own 0.80), column ambiguity 0.79, SLANet token probability 0.24, SLANet tokens below 0.9 0.73, SLANet/NanoOCR column disagreement 0.73, spans 0.71 |
| weak | recognition confidence (mean 0.37, min 0.34), ragged rows 0.55, adjacent fragments 0.58, SLANet's token limit (two tables) |

Empty cells are the clearest sign of a wrong structure: a grid that does not fit the text leaves cells empty (and
spreads one cell's words over several). SLANet's own confidence carries the same information more weakly. Recognition
confidence says little: the words of a wrongly structured table are usually read fine.

## The model

Two logistic regressions (L2 1.0 on standardised features; δ = 0.1 TEDS), multiplied, chosen by leave-one-page-out
validation among one-stage models with forward selection, one- and two-stage models with 2-5 features and ridge
regressions of the gain (all landed within a few points of each other on the curve below; the smallest that held up on
the held-out set ships):

```
Real  = σ(-3.927 + 6.423 · area share + 4.147 · [rows ≥ 2])                         LOPO AUC 0.819 (real vs not)
Wrong = σ(-0.908 + 9.365 · empty-cell share + 0.729 · ln(1 + spanning cells))      LOPO AUC 0.790 (gain > 0.1, real tables)
Risk  = Real × Wrong                                                                LOPO AUC 0.790 (gain > 0.1, all tables), held-out 0.791
Missed (pages without a table block) = σ(-2.611 + 4.561 · uncovered grid area share
           + 2.070 · share of lines WordGraph calls table + 4.139 · page-type table probability)   LOPO AUC 0.838
           (unclassified pages: σ(-1.707 + 5.733 · grid share + 2.292 · line share), AUC 0.745)
```

A page escalates when a table's risk or its missed-table risk reaches the threshold (`TableEscalationOptions`, 0.6 both).

## Cost and quality

The page policy against the alternatives, on the pages routing keeps with NanoOCR (so the routed pages count with
PaddleOCR-VL's TEDS in every row). *Recovered* is the share of the TEDS gain of re-reading every candidate page;
seconds are PaddleOCR-VL's added per candidate page (NanoOCR's ~1-1.6 s is paid on every page anyway).

Leave one page out, all 115 pages (94 candidates, 126 annotated tables):

| policy | pages re-read | PaddleOCR-VL s/page (share) | TEDS | recovered |
| --- | --- | --- | --- | --- |
| never (routing today) | 0 | 0 | 0.543 | 0% |
| `TableOrComplex` pages (`preferTableStructure`) | 38 (40%) | 27.1 (33%) | 0.721 | 46% |
| every page with a NanoOCR table | 65 (69%) | 61.6 (74%) | 0.814 | 70% |
| every candidate page | 94 (100%) | 83.0 (100%) | 0.933 | 100% |
| risk ≥ 0.8 | 17 (18%) | 19.9 (24%) | 0.741 | 51% |
| risk ≥ 0.7 | 25 (27%) | 30.7 (37%) | 0.781 | 61% |
| **risk ≥ 0.6 (default)** | 36 (38%) | 39.6 (48%) | 0.824 | **72%** |
| risk ≥ 0.5 | 47 (50%) | 51.6 (62%) | 0.857 | 80% |
| risk ≥ 0.4 | 57 (61%) | 57.1 (69%) | 0.893 | 90% |
| oracle (true gain per second) | | (29%) | | 87% |

Trained on the sample and the 24 English pages, tested on the 40 held-out pages (34 candidates, 65 annotated tables;
every held-out page has a table, which flatters the `TableOrComplex` row):

| policy | pages re-read | PaddleOCR-VL s/page (share) | TEDS | recovered |
| --- | --- | --- | --- | --- |
| never | 0 | 0 | 0.544 | 0% |
| `TableOrComplex` pages | 18 (53%) | 31.6 (40%) | 0.790 | 64% |
| every page with a NanoOCR table | 28 (82%) | 71.8 (90%) | 0.761 | 56% |
| risk ≥ 0.7 | 7 (21%) | 15.7 (20%) | 0.712 | 44% |
| risk ≥ 0.6 | 8 (24%) | 17.2 (22%) | 0.719 | 45% |
| risk ≥ 0.5 | 16 (47%) | 41.6 (52%) | 0.805 | 68% |
| risk ≥ 0.4 | 23 (68%) | 60.4 (76%) | 0.863 | 83% |

**What this says, honestly.** The signals separate tables well (AUC ~0.8 on tables never seen in fitting), but the page
policy does not reach "70% of the gain at 30% of the cost": across every model tried it recovers ~55% at 30% of
PaddleOCR-VL's time, ~65% at 40% and ~72% at 48%. Three things cap it: a third of the gain is tables the layout missed,
which only page-level signals can find; the gain is lumpy (one merged newspaper table holds nine annotated tables);
and the cost is a whole page, while most of its time is spent on the page's text. Against what exists today it is a
better trade on the pooled pages — 72% of the gain at 48% of the cost where re-reading every page with a table gets 70%
at 74%, and more than `preferTableStructure`'s 46% at 33% — and on the held-out pages it is on the same frontier as
`preferTableStructure` (which recovers 64% at 40% there, between the model's 45% at 22% and 68% at 52%), with a
threshold to move along it. Escalating `TableOrComplex` pages *or* risky tables does not do better (LOPO 70% at 46%).

## Re-reading the table's region instead of the page

The obvious way to cut the cost is to hand PaddleOCR-VL only the risky table's crop. Measured (`crops.py`,
`region_rows.py`, `region_fit.py`: each of the 115 NanoOCR tables on candidate pages cut out with 1.5% of the page as margin
and read by `paddleocr-sharp parse`), it is the worse trade:

| | page re-read | region re-read |
| --- | --- | --- |
| PaddleOCR-VL seconds, mean | 83 per page | 29 per table |
| TEDS of the 96 annotated tables NanoOCR's tables hold | 0.945 | 0.808 |

A table is most of what PaddleOCR-VL spends a page on (a 39-row table's crop took 114 s, its page 136 s), so a region
saves less than its share of the page suggests; and a crop is only as good as NanoOCR's box: where NanoOCR's block holds part
of a table or one of several (a newspaper page whose nine tables NanoOCR merged and cut, a small table whose box NanoOCR drew too
tight) the crop misses the rest, and that is precisely where the risk is high. Leave one page out, the same
denominators as the page table:

| policy | regions re-read | pages re-read (missed tables) | PaddleOCR-VL s/page (share) | TEDS | recovered |
| --- | --- | --- | --- | --- | --- |
| every NanoOCR table's region | 115 (100%) | 0 | 35.3 (42%) | 0.711 | 43% |
| risk ≥ 0.7 | 20 (17%) | 7 | 24.3 (29%) | 0.718 | 45% |
| risk ≥ 0.6 | 34 (30%) | 7 | 29.8 (36%) | 0.736 | 49% |
| risk ≥ 0.5 | 50 (43%) | 8 | 34.4 (42%) | 0.761 | 56% |
| risk ≥ 0.4 | 64 (56%) | 9 | 37.1 (45%) | 0.790 | 63% |

At equal cost the page policy recovers more (61% at 37%, 72% at 48%), so the shipped decision is per page;
`TableEscalationDecision.Regions` still names the tables that tipped it, for a caller that wants to replace only those
tables in NanoOCR's reading with PaddleOCR-VL's.

## What Mosaik should call

Read every page with `ClassifyPages`, `KeepImages`, `SlaNet` and `TableQuality` on, classify it as today, and route with
`PageRouting.Recommend(routedPage, TableEscalationOptions.Default)` in place of `Recommend(category)` /
`preferTableStructure`: pages routing already sends to PaddleOCR-VL or Florence-2 are unchanged; a page it keeps with NanoOCR
goes to PaddleOCR-VL when one of its tables has risk ≥ 0.6, or it has no table block and its missed-table risk is ≥ 0.6.
On these pages that is 38% of the kept pages and 48% of the time of re-reading them all, for 72% of the TEDS that would
buy (0.543 → 0.824). A cheaper point is `Threshold = MissedTableThreshold = 0.7` (27%, 37%, 61%). `TableEscalation.Decide`
gives the same decision with each table's `Real`, `Wrong`, `Risk` and box, for logging or for merging tables; the
`nano-ocr --tables` switch writes it as `<name>.tables.json`. Recording the signals runs no model and changes no output
(`TableQualityTests.CorpusSignals`, and the markdown of the 24 English table pages is byte-identical with and without it)); nor does it cost measurable time (the 24 pages through the CLI, 4 threads, two interleaved rounds: 15.5-16.5 s with it, 15.4-16.5 s without).

## Limits

- 115 pages, 84 real tables, 13 pages with a missed table: the coefficients are rounded to what this supports, and the
  held-out figures move by 10-20 points from one threshold to the next. Re-fit (`fit.py`) when more annotated pages are at
  hand; the features are all in `<name>.tables.json`.
- OmniDocBench's TEDS counts an annotated table against its best-matching predicted table, so a NanoOCR table that is not a
  table costs nothing here; its price is in the text metrics, which this does not model.
- Seconds are PaddleOCR-VL's own on a shared 4-vCPU VM; the shares are what matters.
