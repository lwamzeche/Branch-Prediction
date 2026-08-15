#!/bin/bash
W=1000000; N=10000000
OUT=results/main
mkdir -p $OUT

TRACES="matmul transformer decision_tree diffusion llama3-8b \
        benchbase-tpcc benchbase-twitter benchbase-wikipedia \
        dacapo-kafka dacapo-spring dacapo-tomcat \
        nodeapp-nodeapp mwnginxfpm-wiki \
        renaissance-finagle-chirper renaissance-finagle-http \
        charlie.1006518 merced.467915 delta.507252 whiskey.426708"

run () {  # $1=binary dir  $2=model  $3=tag  $4=trace
  f="$OUT/$4__$3.txt"
  grep -q "ROI INSTRUCTIONS" "$f" 2>/dev/null && { echo "skip $4/$3"; return; }
  echo ">>> $4 / $3  $(date +%H:%M)"
  $1/build/predictor -b $2 -i traces/$4.champsim.trace.gz -w $W -n $N > "$f" 2>&1
}

for t in $TRACES; do
  run .                      tage64kscl tage      $t   # baseline
  run ../LLBP-stock          llbp       stock     $t   # H1
  run ../LLBP-h2             llbp       shadow    $t   # H2
  run ../LLBP-h3only         llbp       gate      $t   # H3
  run ../LLBP-gated          llbp       gateshd   $t   # H3+shadow
done
echo "SWEEP COMPLETE $(date)"
