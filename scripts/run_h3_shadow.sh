#!/bin/bash
# H3 + shadow: per-PC meta-counter with unconditional TAGE update
BIN=./build/predictor
OUT=results/hypotheses/h3_meta_plus_shadow
mkdir -p $OUT

TRACES="matmul transformer decision_tree diffusion llama3-8b"

for t in $TRACES; do
  echo ">>> $t"
  $BIN -b llbp -i traces/$t.champsim.trace.gz \
    -w 1000000 -n 10000000 > $OUT/${t}_llbp_meta_shadow.txt 2>&1
done