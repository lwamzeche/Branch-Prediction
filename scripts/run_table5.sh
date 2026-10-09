

set -u

WARM=${WARM:-100000000}          # paper: 100M warmup
SIM=${SIM:-500000000}            # paper: 500M simulated
MIN_SIM=${MIN_SIM:-50000000}     # skip traces that cannot give at least this much after warmup
MODELS=${MODELS:-"tage64kscl llbp"}
BASE=${BASE:-tage64kscl}         # baseline for the MPKI reduction
TEST=${TEST:-llbp}
TRACE_DIR=${TRACE_DIR:-traces}
TAG=${TAG:-stock}
JOBS=${JOBS:-$(nproc)}
FLAGS=${FLAGS:-"--simulate-btb"}
OUT=results_table5/$TAG
LEN_CACHE=$TRACE_DIR/.trace_lengths.tsv

# The 14 server traces from the LLBP paper; anything else counts as one of yours.
SERVER="mwnginxfpm-wiki dacapo-kafka dacapo-tomcat dacapo-spring \
renaissance-finagle-chirper renaissance-finagle-http benchbase-tpcc \
benchbase-twitter benchbase-wikipedia nodeapp-nodeapp charlie.1006518 \
delta.507252 merced.467915 whiskey.426708"

[ -x ./build/predictor ] || { echo "FATAL: ./build/predictor not found. Run this from a worktree root."; exit 1; }
ls "$TRACE_DIR"/*.champsim.trace.gz >/dev/null 2>&1 || { echo "FATAL: no *.champsim.trace.gz in $TRACE_DIR"; exit 1; }
mkdir -p "$OUT"
touch "$LEN_CACHE"
PLAN=$OUT/plan.tsv

if [ -z "${SUMMARY_ONLY:-}" ]; then
  # ---- 1. Measure each trace (64 bytes per instruction). Cached, so it is slow only once.
  echo "== Checking trace lengths =="
  : > "$PLAN"
  for f in "$TRACE_DIR"/*.champsim.trace.gz; do
    name=$(basename "$f" .champsim.trace.gz)
    gzbytes=$(stat -c %s "$f")
    len=$(awk -F'\t' -v n="$name" -v b="$gzbytes" '$1==n && $2==b {print $3}' "$LEN_CACHE" | tail -1)
    if [ -z "$len" ]; then
      len=$(( $(zcat "$f" 2>/dev/null | wc -c) / 64 ))
      printf '%s\t%s\t%s\n' "$name" "$gzbytes" "$len" >> "$LEN_CACHE"
    fi
    if [ "$len" -ge $(( WARM + SIM )) ]; then
      sim=$SIM; note=full
    else
      sim=$(( (len - WARM) / 1000000 * 1000000 ))
      note=short
    fi
    if [ "$sim" -lt "$MIN_SIM" ]; then
      printf '  %-34s %12s instr   SKIPPED (too short for %s warmup)\n' "$name" "$len" "$WARM"
      continue
    fi
    printf '  %-34s %12s instr   -w %s -n %s  %s\n' "$name" "$len" "$WARM" "$sim" "$note"
    printf '%s\t%s\t%s\t%s\n' "$name" "$len" "$sim" "$note" >> "$PLAN"
  done

  # ---- 2. Run everything, JOBS at a time.
  njobs=$(( $(wc -l < "$PLAN") * $(echo $MODELS | wc -w) ))
  echo
  echo "== Running $njobs simulations, $JOBS at a time. Logs in $OUT/ =="
  git rev-parse --short HEAD > "$OUT/git_sha.txt" 2>/dev/null
  while IFS=$'\t' read -r name len sim note; do
    for m in $MODELS; do
      printf '%s\t%s\t%s\n' "$name" "$sim" "$m"
    done
  done < "$PLAN" | xargs -P "$JOBS" -d '\n' -I{} bash -c '
      IFS=$'"'"'\t'"'"' read -r name sim m <<< "$1"
      log="'"$OUT"'/$name.$m.txt"
      ./build/predictor -b "$m" -i "'"$TRACE_DIR"'/$name.champsim.trace.gz" '"$FLAGS"' \
          -w '"$WARM"' -n "$sim" --output "'"$OUT"'/$name.$m" > "$log" 2>&1
      if grep -q "ROI MPKI" "$log"; then echo "  done   $name  $m"; else echo "  FAILED $name  $m  (see $log)"; fi
    ' _ {}
fi

# ---- 3. Table V.
[ -s "$PLAN" ] || { echo "FATAL: no $PLAN. Run once without SUMMARY_ONLY."; exit 1; }
CSV=$OUT/table5.csv
echo "group,trace,warmup,simulated,roi_instr,${BASE}_mpki,${TEST}_mpki,mpki_reduction_pct" > "$CSV"
while IFS=$'\t' read -r name len sim note; do
  group=ml; for s in $SERVER; do [ "$s" = "$name" ] && group=server; done
  b=$(awk '/ROI MPKI/ {print $NF}' "$OUT/$name.$BASE.txt" 2>/dev/null | tail -1)
  t=$(awk '/ROI MPKI/ {print $NF}' "$OUT/$name.$TEST.txt" 2>/dev/null | tail -1)
  roi=$(awk '/ROI INSTRUCTIONS/ {print $NF}' "$OUT/$name.$TEST.txt" 2>/dev/null | tail -1)
  red=$(awk -v b="$b" -v t="$t" 'BEGIN { if (b != "" && t != "" && b > 0) printf "%.2f", 100 * (b - t) / b }')
  echo "$group,$name,$WARM,$sim,${roi:-},${b:-},${t:-},${red:-}" >> "$CSV"
done < "$PLAN"

echo
echo "== Table V ($TAG): MPKI reduction of $TEST over $BASE. Positive = $TEST is better =="
awk -F, -v base="$BASE" -v test="$TEST" '
  NR == 1 { printf "%-7s %-34s %10s %12s %12s %10s\n", "group", "trace", "sim", base, test, "reduc %"; next }
  { printf "%-7s %-34s %9dM %12s %12s %10s\n", $1, $2, $4 / 1e6, $6, $7, $8
    if ($8 != "") { n[$1]++; sum[$1] += $8; sb[$1] += $6; st[$1] += $7; if ($8 < 0) worse[$1]++ }
    else missing++ }
  END {
    print ""
    for (g in n) {
      printf "%-7s traces: %d   mean of per-trace reductions: %.2f%%   reduction of mean MPKI: %.2f%%   %s worse than %s on: %d\n",
             g, n[g], sum[g] / n[g], 100 * (sb[g] - st[g]) / sb[g], test, base, worse[g] + 0
    }
    if (missing) printf "WARNING: %d trace(s) have no result yet. Check the logs.\n", missing
  }' "$CSV"
echo
echo "Saved: $CSV"