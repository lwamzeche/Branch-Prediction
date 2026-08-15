#!/bin/bash
# H3: per-PC meta-counter, no shadow update
BIN=../LLBP-h3only/build/predictor
OUT=results/hypotheses/h3_meta
mkdir -p $OUT

TRACES="matmul transformer decision_tree diffusion llama3-8b"

for t in $TRACES; do
  echo ">>> $t"
  $BIN -b llbp -i traces/$t.champsim.trace.gz \
    -w 1000000 -n 10000000 > $OUT/${t}_llbp_meta.txt 2>&1
done