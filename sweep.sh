#!/bin/bash
W=10000000; N=100000000
OUT=results/aug15
mkdir -p $OUT

# tier 1: ML traces  |  tier 2: server/datacenter/spec
TRACES="llama3-8b matmul transformer decision_tree diffusion \
        benchbase-tpcc benchbase-twitter benchbase-wikipedia \
        dacapo-kafka dacapo-spring dacapo-tomcat \
        nodeapp-nodeapp mwnginxfpm-wiki \
        renaissance-finagle-chirper renaissance-finagle-http \
        charlie.1006518 merced.467915 delta.507252 whiskey.426708"

run () {  # $1=binary  $2=model  $3=tag  $4=trace
  f="$OUT/$4__$3.txt"
  [ -s "$f" ] && { echo "skip $f"; return; }
  echo ">>> $4 / $3  $(date +%H:%M)"
  $1 -b $2 -i traces/$4.champsim.trace.gz -w $W -n $N > "$f" 2>&1
}

for t in $TRACES; do
  run ./build/predictor              tage64kscl base    $t
  run ./build/predictor              llbp       stock   $t
  run ../LLBP-h3only/build/predictor llbp       gate    $t
  run ../LLBP-gated/build/predictor  llbp       gateshd $t
done
