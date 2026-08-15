#!/bin/bash
# H2: shadow TAGE update, no meta-counter
BIN=../LLBP-h2/build/predictor
OUT=results/hypotheses/h2_shadow
mkdir -p $OUT

TRACES="matmul transformer decision_tree diffusion llama3-8b"

for t in $TRACES; do
  echo ">>> $t"
  $BIN -b llbp -i traces/$t.champsim.trace.gz \
    -w 1000000 -n 10000000 > $OUT/${t}_llbp_shadow.txt 2>&1
done