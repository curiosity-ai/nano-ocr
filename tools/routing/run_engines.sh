#!/bin/bash
# Reads every benchmark set with each engine, one run after another so timings do not share the CPU, and classifies
# the held-out pages. Run from the work directory (ROUTING_WORK): sets/ (make_sets.py), eval/ (PicoOCR's
# tools/pagetype/build_eval.py), odbt/ and an OmniDocBench sample (ODB). Engines: set MYNA, NANO (PicoOCR, then NanoOCR), PADDLE, FLORENCE to
# commands (e.g. MYNA="dotnet .../nano-ocr.dll"); MODELS to Myna's model folder, FLORENCE_MODELS to Florence-2's.
set -u
mkdir -p log out
for s in iam_lines iam_pages cord totaltext funsd printed; do
  $MYNA sets/$s/*.png --models $MODELS --md --out out/myna/$s --sequential > /dev/null 2>log/myna_$s.err
  $MYNA bench sets/$s/*.png --models $MODELS --runs 1 > log/myna_bench_$s.tsv 2>&1
  s0=$(date +%s.%N); $NANO --out out/nano/$s --cores 4 sets/$s/*.png > /dev/null 2>&1
  echo "$s $(ls sets/$s/*.png | wc -l) $(echo "$(date +%s.%N) - $s0" | bc)" >> log/nano_times.txt
  $FLORENCE $FLORENCE_MODELS out/florence/$s sets/$s/*.png > log/florence_$s.tsv 2>log/florence_$s.err
  $PADDLE parse --quantization int8-compute --output-dir out/paddle/$s sets/$s/*.png > log/paddle_$s.log 2>&1
done
find sets odbt/images -type f -print0 | xargs -0 $MYNA classify --threads 1 --models $MODELS > log/classify_sets.tsv
find odbt/images -type f -print0 | xargs -0 $MYNA classify --threads 1 --models $MODELS > log/classify_odbt.tsv
find $ODB/images -type f -print0 | xargs -0 $MYNA classify --threads 1 --models $MODELS > log/classify_odb.tsv
(cd eval && $MYNA classify $(cat files.txt) --models $MODELS > ../log/classify_myna.tsv)
for v in "" "--slanet"; do
  d=out/myna${v:+_slanet}
  find odbt/images -type f -print0 | xargs -0 $MYNA --models $MODELS $v --html --md --out $d/odbt --sequential > /dev/null
  find $ODB/images -type f -print0 | xargs -0 $MYNA --models $MODELS $v --html --md --out $d/odb51 --sequential > /dev/null
done
find odbt/images -type f -print0 | xargs -0 $MYNA bench --models $MODELS --runs 1 > log/myna_bench_odbt.tsv 2>&1
find $ODB/images -type f -print0 | xargs -0 $MYNA bench --models $MODELS --runs 1 > log/myna_bench_odb51_all.tsv 2>&1
$PADDLE parse --quantization int8-compute --output-dir out/paddle/odbt odbt/images/* > log/paddle_odbt.log 2>&1
$PADDLE parse --quantization int8-compute --output-dir out/paddle/odb51 $ODB/images/* > log/paddle_odb51.log 2>&1
