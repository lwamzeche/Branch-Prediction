# Evaluating Last-Level Branch Predictor Behavior on ML-Style Workloads

This repository reproduces and extends experiments on the Last-Level Branch Predictor (LLBP), a context-based branch predictor built on top of a TAGE-SC-L baseline. The goal is to understand why LLBP improves accuracy on 13 of the 14 server workloads it was designed for but regresses on all five ML-style workloads we tested.

The main contribution is a hypothesis-driven analysis showing that LLBP regression cannot be explained by bad override rates alone. Bad overrides explain the one workload where LLBP overrides wrongly most often, `decision_tree`. The other four ML-style workloads regress even though their bad override rates are lower than on the server traces where LLBP helps. On those workloads, LLBP overrides TAGE on branches where its context signal adds little useful information, and most of its apparent wins exist only because TAGE was denied training. A single signed counter shared by all branches suppresses unhelpful overrides. It lowers the mean ML regression from 10.7% to 0.9% and keeps all of LLBP's 10.1% mean gain on the server workloads. The counter costs three bits of storage.

## Main contribution

The central finding is:

> LLBP is workload-dependent. On ML-style traces, the context signal can be weak or nearly constant. In those cases, LLBP may still override TAGE frequently, but those overrides often add little new information. A single usefulness counter shared by all branches makes LLBP selective and removes most of the regression.

The project evaluates this through three hypotheses:

1. **H1:** LLBP regresses because it creates too many bad overrides.
2. **H2:** LLBP regresses because TAGE is denied training when LLBP provides the prediction.
3. **H3:** LLBP regresses because it overrides even when its context signal is not useful.

## Repository structure

```text
bpmodels/llbp/        LLBP implementation
scripts/              Helper scripts for running experiments
results/hypotheses/   Saved output logs from the earlier short hypothesis runs
results_table5/       Logs and summary tables from the full-length runs, one folder per configuration
                      The fix- folders are the final runs used in the paper
traces/               Local trace files, not committed
build/                Local CMake build directory, not committed
```

## Environment setup

The recommended setup is Windows + WSL Ubuntu 22.04.

Install dependencies inside Ubuntu:

```bash
sudo apt update
sudo apt upgrade -y

sudo apt install -y \
  git cmake build-essential libboost-all-dev \
  python3-pip python3-venv parallel wget unzip zstd
```

Clone this repository:

```bash
git clone git@github.com:lwamzeche/Branch-Prediction.git
cd Branch-Prediction
```

Create the Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r analysis/requirements.txt
```

Build the simulator:

```bash
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j$(nproc)
```

Check that the simulator works:

```bash
./build/predictor --help
```

## Trace files

The traces used in the ML-style workload experiments are local files and are not committed to the repository. You can download them from [this Google Drive folder](https://drive.google.com/drive/folders/1dNTxzI_0iY5-jJStvNzRjHJKHcU57qik?usp=sharing). Each of them has more than 300M instructions.

```text
traces/matmul.champsim.trace.gz
traces/decision_tree.champsim.trace.gz
traces/transformer.champsim.trace.gz
traces/diffusion.champsim.trace.gz
traces/llama3-8b.champsim.trace.gz
```

The original LLBP repository also provides a trace download script for the 14 server traces:

```bash
chmod +x utils/download_traces.sh
./utils/download_traces.sh
```

## Basic run command

Each experiment uses the same run length as the LLBP paper:

- 100M warmup instructions
- 200M simulation instructions

Two server traces, `charlie.1006518` and `whiskey.426708`, have 272M and 237M instructions and are replayed to fill this window. Every other trace is longer than 300M instructions. `scripts/run_table5.sh` checks each trace's length before it starts.

Example:

```bash
./build/predictor -b llbp \
  -i traces/matmul.champsim.trace.gz \
  --simulate-btb \
  -w 100000000 \
  -n 200000000
```

To run every trace in `traces/` through both `tage64kscl` and `llbp` and print a summary table:

```bash
SIM=200000000 bash scripts/run_table5.sh
```

Useful result extraction commands:

```bash
grep -H "ROI MPKI" results_table5/*/*.txt
grep -H "LLBP:: LLBPHits" results_table5/*/*.llbp.txt
```

The main metric is conditional MPKI over the simulated region, after warmup:

```text
ROI MPKI
```

The LLBP override breakdown is printed as:

```text
LLBP:: LLBPHits:[NoOv, SameCorr, SameWrong, GoodOv, BadOv]
```

Meaning:

| Field | Meaning |
|---|---|
| `GoodOv` | TAGE would be wrong, LLBP is correct |
| `BadOv` | TAGE would be correct, LLBP is wrong |
| `SameCorr` | TAGE and LLBP are both correct |
| `SameWrong` | TAGE and LLBP are both wrong |
| `NoOv` | LLBP hit, but did not override |

## Baseline results

The baseline comparison is TAGE-SC-L versus the original LLBP.

| Workload | TAGE Baseline MPKI | Original LLBP MPKI | Regression |
|---|---:|---:|---:|
| matmul | 0.3249 | 0.3275 | +0.8% |
| decision_tree | 19.2702 | 19.3555 | +0.4% |
| transformer | 0.3487 | 0.3516 | +0.8% |
| diffusion | 0.0998 | 0.1157 | +15.9% |
| llama3-8b | 0.0059 | 0.0080 | +35.6% |
| mean | | | +10.7% |

The original LLBP regresses on all five ML-style traces. The regression is largest on `diffusion` and `llama3-8b`, and below 1% on `matmul`, `decision_tree`, and `transformer`. The MPKI of `llama3-8b` is very low. Over the 200M-instruction window, 417 extra mispredictions give it a 35.6% regression.

On the 14 server traces from the LLBP paper, the same original LLBP reduces MPKI by 10.1% on average and improves 13 of the 14 traces, which is in line with the roughly 8-9% average reported in the paper. So the simulator setup reproduces LLBP where LLBP is meant to work, and the ML regression is not a setup artifact.

## Hypothesis 1: Bad override rates are misleading

### Hypothesis

LLBP regresses because its override rule is too aggressive and creates too many bad overrides.

### Result

This hypothesis holds for one workload. On the other four, the bad override rate is lower than on the server traces.

Counts below are from the full-length runs (100M warmup / 200M simulated).

| Workload | GoodOv | BadOv | SameCorr | SameWrong | Total LLBP Overrides | Bad Override Rate |
|---|---:|---:|---:|---:|---:|---:|
| matmul | 152 | 544 | 77,425 | 152 | 78,273 | 0.70% |
| decision_tree | 7,391 | 27,840 | 562,757 | 7,011 | 604,999 | 4.60% |
| transformer | 15,254 | 1,815 | 1,387,493 | 938 | 1,405,500 | 0.13% |
| diffusion | 70,300 | 1,833 | 4,075,934 | 2,777 | 4,150,844 | 0.04% |
| llama3-8b | 82,840 | 454 | 576,585 | 111 | 659,990 | 0.07% |
| server (14 traces) | 11.0M | 428K | 36.7M | 501K | 48.6M | 0.9% |

The table below turns each MPKI gap into extra mispredictions over the 200M-instruction window and compares it with the number of bad overrides. A share of 100% or more means bad overrides alone account for the whole regression.

| Workload | Extra mispredictions vs. TAGE | BadOv | BadOv as share of extra |
|---|---:|---:|---:|
| matmul | 515 | 544 | 106% |
| decision_tree | 17,057 | 27,840 | 163% |
| transformer | 578 | 1,815 | 314% |
| diffusion | 3,177 | 1,833 | 58% |
| llama3-8b | 417 | 454 | 109% |

### Interpretation

The workloads split into two groups.

On `decision_tree`, H1 holds. Its bad override rate is 4.6%, about 5 times the server rate, and bad overrides outnumber good ones by more than three to one. LLBP is overriding too aggressively there, and its bad overrides are enough to explain the regression.

On `matmul`, `transformer`, `diffusion`, and `llama3-8b`, the bad override rate is at most 0.7%. That is below the 0.9% seen on the server traces, where LLBP helps, yet all four regress. `llama3-8b` regresses the most of any workload while its good overrides outnumber its bad ones by more than a hundred to one. The bad override rate cannot tell a workload where LLBP helps from one where it hurts.

Rates are the wrong unit. Prediction on these workloads is already close to perfect, so even a large relative regression can be only 417 extra mispredictions, as on `llama3-8b`. Counted this way, bad overrides cover the whole regression on every workload except `diffusion`, where they cover 58%.

Most LLBP overrides also agree with TAGE (`SameCorr` or `SameWrong`), from 87% on `llama3-8b` to 99% on `matmul`, so most of LLBP's activity changes nothing.

The open question is why 82,840 good overrides on `llama3-8b` do not offset 454 bad ones. H2 answers it.

### Earlier short runs

H1 was first marked as falsified based on the earlier short runs (1M warmup / 10M simulated, compact traces), where the bad override rate stayed below 0.7% on all four kernels. Those counts use a much shorter warmup and window, so they are not comparable to the full-length runs above. They are kept here for reference.

| Workload | GoodOv | BadOv | SameCorr | SameWrong | Total LLBP Overrides | Bad Override Rate |
|---|---:|---:|---:|---:|---:|---:|
| decision_tree | 7,261 | 233 | 26,207 | 128 | 33,829 | 0.69% |
| diffusion | 2,218 | 135 | 24,165 | 30 | 26,548 | 0.51% |
| matmul | 10,410 | 499 | 110,264 | 155 | 121,328 | 0.41% |
| transformer | 4,145 | 189 | 82,559 | 41 | 86,934 | 0.22% |

## Hypothesis 2: TAGE training interference

### Hypothesis

LLBP regresses because TAGE is denied training whenever LLBP provides the final prediction.

### Code change

In `bpmodels/llbp/llbp.cc`, change the TAGE update rule from:

```cpp
bool updateTAGE = !llbp.isProvider;
```

to:

```cpp
bool updateTAGE = true;
```

This makes TAGE keep learning even when LLBP provides the final prediction.

### Result

Shadow-updating TAGE does not fix the regression. All five workloads end up slightly less accurate than with the original LLBP.

| Workload | TAGE Baseline MPKI | Original LLBP MPKI | Shadow LLBP MPKI |
|---|---:|---:|---:|
| matmul | 0.3249 | 0.3275 | 0.3296 |
| decision_tree | 19.2702 | 19.3555 | 19.4024 |
| transformer | 0.3487 | 0.3516 | 0.3525 |
| diffusion | 0.0998 | 0.1157 | 0.1170 |
| llama3-8b | 0.0059 | 0.0080 | 0.0091 |

The shadow update also lowers LLBP's mean server improvement from 10.1% to 8.0%.

The apparent good overrides collapse when TAGE keeps learning. These are full-length counts for the three workloads where LLBP shows the most apparent wins.

| Workload | Original GoodOv | Shadow GoodOv |
|---|---:|---:|
| transformer | 15,254 | 1,194 |
| diffusion | 70,300 | 574 |
| llama3-8b | 82,840 | 27 |

The earlier short runs (1M warmup / 10M simulated, compact traces) showed the same collapse on all four kernels:

| Workload | Original GoodOv | Shadow GoodOv |
|---|---:|---:|
| matmul | 10,410 | 46 |
| decision_tree | 7,261 | 48 |
| transformer | 4,145 | 29 |
| diffusion | 2,218 | 42 |

### Interpretation

Training interference exists, but it is not the full explanation.

The collapse in `GoodOv` shows that most original LLBP “good overrides” happened because TAGE had been denied training. Once TAGE keeps learning, those apparent wins disappear. However, MPKI does not return to the TAGE baseline, so TAGE training interference alone is not the root cause. Removing the illusory wins leaves the real errors in place, and LLBP keeps participating on branches where it adds nothing.

The full-length counts from H1 show the same thing without the shadow update. `GoodOv` and `BadOv` are judged against LLBP's internal TAGE, which is not trained when LLBP provides the prediction. On `llama3-8b`, LLBP has 82,840 good overrides and 454 bad ones but still ends up worse than TAGE. The internal TAGE must therefore make at least 82,386 more mispredictions than a standalone TAGE, which cancels more than 99% of the apparent wins. On `diffusion`, the training loss outweighs all of LLBP's good overrides, which is why bad overrides cover only 58% of its regression.

This experiment is what led to H3. If most of LLBP's wins only exist because TAGE was not trained, then the better question is whether LLBP is actually helping.

## Hypothesis 3: LLBP should not override when context is uninformative

### Hypothesis

LLBP should be gated per branch PC. If LLBP has not historically helped a branch, it should stop overriding TAGE for that branch.

We tested this first with one counter per branch PC. The final design uses a single counter shared by all branches, which works better on both workload classes. See [Server workloads and the final design](#server-workloads-and-the-final-design).

### Mechanism

The H3 design adds a per-PC signed meta-counter:

- Increment when LLBP would be correct and TAGE would be wrong.
- Decrement when LLBP would be wrong and TAGE would be correct.
- Allow LLBP to override only when the counter is nonnegative.
- Suppress LLBP when the counter is negative.

When LLBP is suppressed for a branch, its prediction is no longer forced through. The statistical corrector and loop predictor are allowed to overrule it, and TAGE is trained on that branch.

This first version keeps one counter per branch PC in an unbounded map (`pcMetaCtr`), so its storage grows with the number of branches in the program. That is fine for testing the idea but could not be built in hardware. The final design keeps exactly the same update and override rules and stores the counters in a fixed-size table. With one entry, every branch shares a single counter. See [Gate table size and counter width](#gate-table-size-and-counter-width) below. The H3 results in this section come from the unbounded version.

### Core code idea

In `predict()`:

```cpp
#ifdef OVERWRITE_SCL
    if (llbp.isProvider) {
        auto mc = pcMetaCtr.find(pc);
        if (mc != pcMetaCtr.end() && mc->second < 0) {
            llbp.isProvider = false;   // meta says do not override
        } else {
            provider = BASE;
            return llbp.pred;
        }
    }
#endif
```

In `updateTables()`:

```cpp
if (llbp.hit) {
    bool llbp_would_correct = (resolveDir == llbp.pred);
    bool tage_would_correct = tageCorrect(resolveDir);

    if (llbp_would_correct && !tage_would_correct) {
        auto& c = pcMetaCtr[pc];
        if (c < 3) c++;
    } else if (!llbp_would_correct && tage_would_correct) {
        auto& c = pcMetaCtr[pc];
        if (c > -4) c--;
    }
}
```

### H3-only result

With the full-length runs, the unbounded per-PC gate lowers the mean ML regression from 10.7% to 7.2% and keeps 9.9% of LLBP's 10.1% server gain. Per-trace numbers are in `results_table5/fix-gateonly/table5.csv`.

H3-only strongly suppresses unnecessary LLBP overrides (counts from the earlier short runs, 1M warmup / 10M simulated, compact traces):

| Workload | Original Overrides | H3-only Overrides | Reduction |
|---|---:|---:|---:|
| matmul | 121,328 | 1,427 | 98.8% |
| decision_tree | 33,829 | 401 | 98.8% |
| transformer | 86,934 | 11,414 | 86.9% |
| diffusion | 26,548 | 6,782 | 74.5% |

### Interpretation

The per-PC meta-counter learns which branches benefit from LLBP and which branches are better left to TAGE. It helps, but it removes only part of the ML regression. Most of what remains comes from `llama3-8b`. A per-PC gate has to learn separately for each branch whether LLBP helps. On these workloads the usefulness of context is a property of the whole program, so the single shared counter in the final design does better.

## H3 + shadow update ablation

A stronger ablation combines the H3 per-PC meta-counter with the H2 shadow update.

### Code change

Use the H3 meta-counter and also set:

```cpp
bool updateTAGE = true;
```

### Result

With an unbounded per-PC table, adding the shadow update lowers the mean ML regression from 7.2% to 2.6%, mostly because `llama3-8b` improves. Across the server traces it cuts the mean improvement from 9.9% to 7.6%. Per-trace numbers are in `results_table5/fix-gate-shadow/table5.csv`.

Override volume after H3 + shadow (counts from the earlier short runs, 1M warmup / 10M simulated, compact traces):

| Workload | Original Overrides | H3 + Shadow Overrides | Reduction |
|---|---:|---:|---:|
| matmul | 121,328 | 2,437 | 98.0% |
| decision_tree | 33,829 | 485 | 98.6% |
| transformer | 86,934 | 34,908 | 59.8% |
| diffusion | 26,548 | 11,561 | 56.5% |

### Interpretation

H3 + shadow removes more of the ML regression than H3-only. It keeps TAGE trained while also suppressing LLBP when context is not useful. However, it gives up part of LLBP's server benefit. The single counter in the final design does better than both on both workload classes.

## Server workloads and the final design

LLBP was designed for server workloads, so a fix for the ML traces should not give up what LLBP gains there. The table shows the mean MPKI reduction over TAGE for each configuration (positive is better than TAGE).

| Configuration | Server traces (14) | ML-style traces (5) |
|---|---:|---:|
| Original LLBP | 10.1% | -10.7% |
| H3 + shadow, unbounded per-PC | 7.6% | -2.6% |
| H3-only, unbounded per-PC | 9.9% | -7.2% |
| Single counter, 3 bits (final) | 10.1% | -0.9% |

The single counter keeps all of LLBP's server benefit while lowering the ML regression from 10.7% to 0.9%. With the shadow update added to a per-PC gate, the server benefit drops to 7.6%. LLBP is built so that LLBP and TAGE hold different patterns, and training TAGE on LLBP hits gives up part of that separation on the workloads where LLBP is most useful.

The final design is therefore a single three-bit counter shared by all branches, with LLBP's original update policy. The shadow update stays in the project as the experiment that exposed the training interference and motivated the gate, and as an ablation.

### Final design results on the ML-style traces

| Workload | TAGE Baseline MPKI | Original LLBP MPKI | Final Gate MPKI | Change vs. TAGE |
|---|---:|---:|---:|---:|
| matmul | 0.3249 | 0.3275 | 0.3258 | +0.3% |
| decision_tree | 19.2702 | 19.3555 | 19.3033 | +0.2% |
| transformer | 0.3487 | 0.3516 | 0.3495 | +0.2% |
| diffusion | 0.0998 | 0.1157 | 0.1038 | +4.0% |
| llama3-8b | 0.0059 | 0.0080 | 0.0059 | 0.0% |
| mean | | | | +0.9% |

On `llama3-8b`, LLBP does not override once in the measured window, so accuracy returns to the baseline.

### Final design results on the server traces

Change in MPKI against TAGE. Negative is better. † marks the two traces replayed to fill the window.

| Workload | TAGE MPKI | LLBP | LLBP + gate |
|---|---:|---:|---:|
| nodeapp-nodeapp | 4.4319 | -26.5% | -26.9% |
| mwnginxfpm-wiki | 3.1110 | -18.5% | -18.3% |
| merced.467915 | 4.0806 | -13.9% | -14.5% |
| dacapo-kafka | 0.2657 | -13.6% | -14.1% |
| benchbase-tpcc | 3.7616 | -12.9% | -12.7% |
| finagle-chirper | 0.4896 | -11.0% | -11.2% |
| dacapo-spring | 3.5933 | -10.4% | -10.6% |
| benchbase-wikipedia | 2.5849 | -10.2% | -10.6% |
| dacapo-tomcat | 3.3823 | -6.9% | -5.8% |
| charlie.1006518 † | 2.9042 | -5.9% | -6.4% |
| whiskey.426708 † | 5.3563 | -5.1% | -5.0% |
| benchbase-twitter | 3.0476 | -3.9% | -3.8% |
| finagle-http | 2.7917 | -3.0% | -4.1% |
| delta.507252 | 1.0764 | +0.9% | +2.4% |
| mean | | -10.1% | -10.1% |

The gated version improves MPKI by 10.1% on average, the same as LLBP. Among the traces LLBP improves, the largest loss is `dacapo-tomcat`, where a 6.9% gain falls to 5.8%. The gate improves on LLBP on eight traces, most on `finagle-http`, where a 3.0% gain grows to 4.1%. LLBP regresses only on `delta.507252`, and the gate raises this regression from 0.9% to 2.4%. A 1,024-entry per-PC table holds it at 1.4%, which suggests a finer signal helps when usefulness varies between branches.

Disabling LLBP whenever accuracy is already high would not work either. `dacapo-kafka` and `finagle-chirper` run below 0.5 MPKI, yet LLBP improves them by 13.6% and 11.0%, while `decision_tree` regresses at 19.3 MPKI.

## Why context is uninformative on ML workloads

To test this directly, we counted the distinct context IDs LLBP forms in each run. We also counted how often the context changes from one LLBP lookup to the next. LLBP hashes the context into 16,384 possible IDs. Results are in `results_table5/fix-ctx/`.

| Trace | Distinct context IDs (of 16,384) | Context changes per 100 lookups |
|---|---:|---:|
| matmul | 45 | 0.003 |
| decision_tree | 113 | 6.7 |
| transformer | 212 | 1.1 |
| diffusion | 560 | 1.1 |
| llama3-8b | 2,406 | 15.5 |
| server traces | 15,693 to 16,384 | 9.1 to 27.0 |

The server traces use almost every ID. The ML workloads use between 45 and 2,406. `llama3-8b` changes context on 15.5% of lookups, but it moves among only 2,406 contexts.

## Checking the evaluation window

To check that the 200M-instruction window is long enough, we measured MPKI over each 50M-instruction interval of the window. These come from runs of 50M, 100M, 150M, and 200M simulated instructions after 100M warmup. Results are in `results_table5/fix-warmup/`.

Change in MPKI from TAGE to LLBP in each interval:

| Workload | 1st 50M | 2nd 50M | 3rd 50M | 4th 50M |
|---|---:|---:|---:|---:|
| matmul | +1.0% | below 0.001 MPKI for both | +0.5% | below 0.001 MPKI for both |
| decision_tree | +0.4% | -0.2% | +0.5% | +1.1% |
| transformer | +0.3% | +1.4% | +0.7% | +1.3% |
| diffusion | +15.7% | +21.4% | +14.2% | +12.8% |
| llama3-8b | +36.5% | +19.5% | +62.6% | +11.9% |

LLBP is less accurate than TAGE in 19 of the 20 intervals. If LLBP only needed more time to train, its regression would shrink steadily over the window. It does not. On `decision_tree` and `transformer`, the gap in the last interval is larger than in the first.

## Gate table size and counter width

The gate counters live in a fixed-size table. With one entry, the table is the single counter of the final design. With more entries, it is a per-PC gate.

### How it works

- The table has `2^GATE_LOG_ENTRIES` entries, each a signed saturating counter of `GATE_BITS` bits.
- The default on `main` is 1 entry x 3 bits (range -4 to +3), which is the single shared counter. Setting `GATE_LOG_ENTRIES` to 10 gives 1,024 entries, which is 384 bytes.
- All entries start at 0, which means "allow LLBP to override", the same default as the map.
- A branch finds its entry by folding its PC down to the index width. The low bits are not dropped, because x86 branches are not 4-byte aligned. With one entry, every branch maps to the same counter.
- The table is untagged and direct-mapped, like TAGE's base bimodal table. Nothing is ever allocated or evicted.

In `bpmodels/llbp/llbp.cc`:

```cpp
#ifndef GATE_LOG_ENTRIES
#define GATE_LOG_ENTRIES 0
#endif
#ifndef GATE_BITS
#define GATE_BITS 3
#endif

// Finite gate table: 2^GATE_LOG_ENTRIES untagged entries of GATE_BITS-bit counters
static constexpr uint32_t GATE_ENTRIES = 1u << GATE_LOG_ENTRIES;
static constexpr int GATE_MAX = (1 << (GATE_BITS - 1)) - 1;
static constexpr int GATE_MIN = -(1 << (GATE_BITS - 1));
static int8_t gateTable[GATE_ENTRIES];

static inline int8_t& gateCtr(uint64_t pc) {
    uint64_t h = pc ^ (pc >> GATE_LOG_ENTRIES) ^ (pc >> (2 * GATE_LOG_ENTRIES));
    return gateTable[h & (GATE_ENTRIES - 1)];
}
```

`predict()` checks `gateCtr(pc) < 0` instead of looking up the map, and `updateTables()` increments or decrements `gateCtr(pc)` between `GATE_MIN` and `GATE_MAX` instead of the fixed -4 and +3.

### What happens when branches share a counter

Every branch always maps to exactly one entry. When a program has more gate-relevant branches than entries, several branches share one counter, and that counter holds their combined vote:

- If all branches sharing an entry are helped by LLBP, or all are hurt by it, the shared counter makes the right decision for all of them.
- If they disagree, whichever branch trains the counter more often wins, and the others get the wrong decision.

A wrong gate decision never corrupts LLBP's or TAGE's tables. It only picks which of two real predictions is used, and the counter keeps training, so it corrects itself over time.

The single counter is the extreme case, where every branch shares one vote. On the ML workloads this works best, because context is uninformative for the whole program. On the server traces, the shared counter still keeps all of LLBP's gain.

### Checking which configuration ran

Every LLBP log prints the table configuration with the stats:

```text
GATE:: Entries:1024, Bits:3, Storage:384B, NonZero:969(0.9463)
```

For the single counter it shows `Entries:1`. `NonZero` is the number of entries currently holding a non-zero counter, a rough measure of how crowded the table is. The stats are printed several times during a run. The last line is the final state.

```bash
grep -h "^GATE::" results_table5/fix-gate1/*.llbp.txt | cut -d, -f1-3 | sort -u
```

### Table size and counter width results

Mean MPKI reduction over TAGE-SC-L (positive is better than TAGE), 100M warmup / 200M simulated, same traces as above:

| Configuration | Storage | Server traces (14) | ML-style traces (5) | Results folder |
|---|---:|---:|---:|---|
| Original LLBP, no gate | 0 | 10.06% | -10.72% | `fix-stock` |
| **Single counter, 3 bits (final)** | **3 bits** | **10.12%** | **-0.94%** | `fix-gate1` |
| Unbounded per-PC map | grows with the program | 9.91% | -7.23% | `fix-gateonly` |
| 1,024 entries x 3 bits | 384 B | 9.95% | -6.05% | `fix-gate` |
| 256 entries x 3 bits | 96 B | 10.21% | -7.50% | `fix-gate256` |
| 1,024 entries x 2 bits | 256 B | 9.95% | -8.13% | `fix-gate1k_2b` |
| 1,024 entries x 1 bit | 128 B | 9.74% | -4.45% | `fix-gate1k_1b` |

How to read it:

- **The single counter gives the lowest ML regression.** It is 0.9%, against 4.5% to 8.1% for the per-PC tables, for three bits of storage.
- **Every configuration keeps the server gain.** The server mean stays between 9.7% and 10.2%.
- **The ML means move around because of `llama3-8b`.** Its MPKI is about 0.006, so 417 extra mispredictions give it a 35.6% regression. Most of the gap between the single counter and the per-PC tables comes from this trace.
- **A per-PC table helps `delta.507252`.** The 1,024-entry table holds its regression at 1.4%, against 2.4% for the single counter.

Per-trace numbers are in `results_table5/<folder>/table5.csv`. The `fix-` folders are the final runs. The folders without the prefix are from before a fix to how the trace reader detects branches, and are kept for reference.

### Changing the table size

Edit the two defines at the top of `bpmodels/llbp/llbp.cc`, rebuild, and run with a new `TAG` so earlier results are not overwritten. Passing `-DGATE_...` flags through CMake does not work, because `CMakeLists.txt` sets `CMAKE_CXX_FLAGS` directly.

```bash
# 256 entries x 3 bits
sed -i "s/^#define GATE_LOG_ENTRIES .*/#define GATE_LOG_ENTRIES 8/" bpmodels/llbp/llbp.cc
sed -i "s/^#define GATE_BITS .*/#define GATE_BITS 3/" bpmodels/llbp/llbp.cc
cmake --build build -j$(nproc)

SIM=200000000 TAG=test-gate256 bash scripts/run_table5.sh
```

`GATE_LOG_ENTRIES` is the log2 of the entry count (0 = 1, 8 = 256, 10 = 1,024, 12 = 4,096). Storage is entries x bits / 8 bytes. Wait for a run to finish before rebuilding, because a rebuild replaces the binary the run is using.

The unbounded-map version is in the history of the `h3-only-rebuild` branch, in the commit before the finite table was added.

## Final conclusion

LLBP regression on these ML-style workloads cannot be explained by bad override rates alone. On `decision_tree`, LLBP overrides wrongly about 5 times as often as on the server traces. On `matmul`, `transformer`, `diffusion`, and `llama3-8b`, it regresses with bad override rates below the server rate. It stays active when its context signal carries little information beyond TAGE, and its apparent wins mostly come from TAGE being denied training. The ML workloads form between 45 and 2,406 distinct contexts, against at least 15,693 on the server traces.

The usefulness gate makes LLBP selective:

- It allows LLBP to override while LLBP has helped at least as often as it has hurt.
- It suppresses LLBP when TAGE has been better.
- It lowers the mean ML regression from 10.7% to 0.9%.
- It keeps all of LLBP's benefit on the server traces (10.1% mean MPKI reduction, the same as LLBP).
- It is cheap. One 3-bit counter shared by all branches beats every per-PC table we tested.

The broader lesson is that context-based last-level predictors need runtime usefulness gating. A fixed longest-history-wins or context-hit-based override policy is not robust across diverse workloads.

## Branch guide

Branch organization:

```text
main                 Final design: one 3-bit usefulness counter shared by all branches
h3-only-rebuild      Per-PC meta-counter experiment, 1,024-entry x 3-bit table
h2-shadow-rebuild    Shadow TAGE update experiment
h3-meta-counter      Original, unmodified LLBP used for the baseline runs (the name is historical)
shadow-plus-gate     Tag on the earlier main: per-PC meta-counter + shadow update ablation
```

## Reproducing the saved result tables

To inspect the full-length results (100M warmup / 200M simulated):

```bash
cat results_table5/fix-*/table5.csv
grep -H "ROI MPKI" results_table5/fix-*/*.txt
```

On `main`, the `fix-` folders hold every final run used in the paper. `fix-stock` is TAGE and the original LLBP, `fix-shadow` is the shadow update, and `fix-gate-shadow` is the per-PC gate with the shadow update. `fix-gate1` is the final single counter. `fix-gateonly`, `fix-gate`, `fix-gate256`, `fix-gate1k_2b`, and `fix-gate1k_1b` are the per-PC gate sizes. `fix-ctx` holds the context counts, and `fix-warmup` holds the interval check.

To inspect saved MPKI values from the earlier short runs:

```bash
grep -H "Cond MPKI" results/hypotheses/h1_original/*.txt
grep -H "Cond MPKI" results/hypotheses/h2_shadow/*.txt
grep -H "Cond MPKI" results/hypotheses/h3_meta/*.txt
grep -H "Cond MPKI" results/hypotheses/h3_meta_plus_shadow/*.txt
```

To inspect saved override breakdowns:

```bash
grep -H "LLBP:: LLBPHits" results/hypotheses/h1_original/*.txt
grep -H "LLBP:: LLBPHits" results/hypotheses/h2_shadow/*.txt
grep -H "LLBP:: LLBPHits" results/hypotheses/h3_meta/*.txt
grep -H "LLBP:: LLBPHits" results/hypotheses/h3_meta_plus_shadow/*.txt
```

## Notes

- `build/`, `.venv/`, and `traces/` should remain local and should not be committed.
- The saved result logs in `results/hypotheses/` and `results_table5/` are small enough to keep for reproducibility.
- Any structural predictor change requires rebuilding the simulator before rerunning experiments.
