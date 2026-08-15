#!/usr/bin/env bash
set -e

mkdir -p results/hypotheses/h1_original

TRACES=(
  "traces/matmul.champsim.trace.gz"
  "traces/decision_tree.champsim.trace.gz"
  "traces/transformer.champsim.trace.gz"
  "traces/diffusion.champsim.trace.gz"
  "traces/llama3-8b.champsim.trace.gz"
)

for trace in "${TRACES[@]}"; do
  name=$(basename "$trace" .champsim.trace.gz)
  echo "Running H1 original: $name"

  ./build/predictor -b tage64kscl -i "$trace" -w 1000000 -n 10000000 \
    > "results/hypotheses/h1_original/${name}_tage.txt" 2>&1

  ../LLBP-stock/build/predictor -b llbp -i "$trace" -w 1000000 -n 10000000 \
    > "results/hypotheses/h1_original/${name}_llbp.txt" 2>&1
done