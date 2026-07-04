# Evaluating Last-Level Branch Predictor Behavior on ML-Style Workloads

This repository reproduces and extends experiments on the Last-Level Branch Predictor (LLBP), a context-based branch predictor built on top of a TAGE-SC-L baseline. The goal is to understand why LLBP improves accuracy on some server-style workloads but regresses on several compact ML-style workloads.

The main contribution is a hypothesis-driven analysis showing that LLBP regression is not mainly caused by excessive bad overrides. Instead, LLBP often overrides TAGE on branches where its context signal adds little useful information. A simple per-PC meta-counter suppresses unhelpful overrides and recovers most of the lost accuracy.

## Main contribution

The central finding is:

> LLBP is workload-dependent. On compact ML-style traces, the context signal can be weak or nearly constant. In those cases, LLBP may still override TAGE frequently, but those overrides often add little new information. A lightweight per-PC usefulness gate makes LLBP selective and substantially reduces the regressions.

The project evaluates this through three hypotheses:

1. **H1:** LLBP regresses because it creates too many bad overrides.
2. **H2:** LLBP regresses because TAGE is denied training when LLBP provides the prediction.
3. **H3:** LLBP regresses because it overrides even when its context signal is not useful for that branch.

## Repository structure

```text
bpmodels/llbp/        LLBP implementation
scripts/              Helper scripts for running experiments
results/hypotheses/   Saved output logs from hypothesis experiments
traces/               Local trace files, not committed
build/                Local CMake build directory, not committed
```

## Environment setup

The recommended setup is Windows + WSL Ubuntu 22.04.

Install dependencies inside Ubuntu:

```bash
sudo apt update
sudo apt upgrade -y

sudo apt install -y \\
  git cmake build-essential libboost-all-dev \\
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

The traces used in the ML-style workload experiments are local files and are not committed to the repository: but feel free to download them from here: https://drive.google.com/drive/folders/1dNTxzI_0iY5-jJStvNzRjHJKHcU57qik?usp=sharing

```text
traces/matmul.champsim.trace.gz
traces/decision_tree.champsim.trace.gz
traces/transformer.champsim.trace.gz
traces/diffusion.champsim.trace.gz
```

The original LLBP repository also provides a trace download script:

```bash
chmod +x utils/download_traces.sh
./utils/download_traces.sh
```

## Basic run command

Each experiment uses:

- 1M warmup instructions
- 10M simulation instructions

Example:

```bash
./build/predictor -b llbp \\
  -i traces/matmul.champsim.trace.gz \\
  -w 1000000 \\
  -n 10000000
```

Useful result extraction commands:

```bash
grep -H "Cond MPKI" results/hypotheses/*/*.txt
grep -H "LLBP:: LLBPHits" results/hypotheses/*/*.txt
```

The main metric is conditional MPKI:

```text
Cond MPKI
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
| matmul | 0.6958 | 0.7565 | +8.7% |
| decision_tree | 0.7331 | 0.7772 | +6.0% |
| transformer | 0.7075 | 0.7315 | +3.4% |
| diffusion | 0.7068 | 0.7158 | +1.3% |

The original LLBP regresses on all four ML-style traces.

## Hypothesis 1: Bad overrides are not the main cause

### Hypothesis

LLBP regresses because its override rule is too aggressive and creates too many bad overrides.

### Result

This hypothesis is falsified. Bad override rates are very low across the ML-style workloads.

| Workload | GoodOv | BadOv | SameCorr | SameWrong | Total LLBP Overrides | Bad Override Rate |
|---|---:|---:|---:|---:|---:|---:|
| decision_tree | 7,261 | 233 | 26,207 | 128 | 33,829 | 0.69% |
| diffusion | 2,218 | 135 | 24,165 | 30 | 26,548 | 0.51% |
| matmul | 10,410 | 499 | 110,264 | 155 | 121,328 | 0.41% |
| transformer | 4,145 | 189 | 82,559 | 41 | 86,934 | 0.22% |

### Interpretation

The key observation is that `SameCorr` dominates. LLBP participates heavily, but most of the time it agrees with TAGE instead of adding new useful information.

For example, on `matmul`, LLBP overrides 121,328 times, but 110,264 of those are `SameCorr`. This means LLBP is very active, but it is usually not providing unique predictive value.

Therefore, the issue is not that LLBP is making a huge number of bad overrides. The deeper issue is that LLBP is overriding in places where context is not informative enough.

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

Shadow-updating TAGE does not fix the regressions.

| Workload | TAGE Baseline MPKI | Original LLBP MPKI | Shadow LLBP MPKI | Interpretation |
|---|---:|---:|---:|---|
| matmul | 0.6958 | 0.7565 | 0.7696 | Worse |
| decision_tree | 0.7331 | 0.7772 | 0.7630 | Better, but still regresses |
| transformer | 0.7075 | 0.7315 | 0.7346 | About same/worse |
| diffusion | 0.7068 | 0.7158 | 0.7162 | About same |

The apparent good overrides collapse when TAGE keeps learning:

| Workload | Original GoodOv | Shadow GoodOv |
|---|---:|---:|
| matmul | 10,410 | 46 |
| decision_tree | 7,261 | 48 |
| transformer | 4,145 | 29 |
| diffusion | 2,218 | 42 |

### Interpretation

Training interference exists, but it is not the full explanation.

The collapse in `GoodOv` shows that many original LLBP “good overrides” happened because TAGE had been denied training. Once TAGE keeps learning, those apparent wins disappear. However, MPKI does not return to the TAGE baseline, so TAGE training interference alone is not the root cause.

## Hypothesis 3: LLBP should not override when context is uninformative

### Hypothesis

LLBP should be gated per branch PC. If LLBP has not historically helped a branch, it should stop overriding TAGE for that branch.

### Mechanism

The H3 design adds a per-PC signed meta-counter:

- Increment when LLBP would be correct and TAGE would be wrong.
- Decrement when LLBP would be wrong and TAGE would be correct.
- Allow LLBP to override only when the counter is nonnegative.
- Suppress LLBP when the counter is negative.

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

| Workload | TAGE Baseline MPKI | Original LLBP MPKI | H3-only Meta MPKI | Effect |
|---|---:|---:|---:|---|
| matmul | 0.6958 | 0.7565 | 0.7025 | Large improvement |
| decision_tree | 0.7331 | 0.7772 | 0.7421 | Large improvement |
| transformer | 0.7075 | 0.7315 | 0.7096 | Large improvement |
| diffusion | 0.7068 | 0.7158 | 0.7096 | Improvement |

H3-only strongly suppresses unnecessary LLBP overrides:

| Workload | Original Overrides | H3-only Overrides | Reduction |
|---|---:|---:|---:|
| matmul | 121,328 | 1,427 | 98.8% |
| decision_tree | 33,829 | 401 | 98.8% |
| transformer | 86,934 | 11,414 | 86.9% |
| diffusion | 26,548 | 6,782 | 74.5% |

### Interpretation

The per-PC meta-counter works because it learns which branches benefit from LLBP and which branches are better left to TAGE. On ML-style workloads, many branches are loop- or structure-dominated, so TAGE already handles them well. The meta-counter prevents LLBP from overriding those branches unnecessarily.

## H3 + shadow update ablation

A stronger ablation combines the H3 per-PC meta-counter with the H2 shadow update.

### Code change

Use the H3 meta-counter and also set:

```cpp
bool updateTAGE = true;
```

### Result

| Workload | TAGE Baseline MPKI | Original LLBP MPKI | H3 + Shadow MPKI | Effect |
|---|---:|---:|---:|---|
| matmul | 0.6958 | 0.7565 | 0.6963 | Nearly eliminates regression |
| decision_tree | 0.7331 | 0.7772 | 0.7445 | Removes most regression |
| transformer | 0.7075 | 0.7315 | 0.7168 | Removes most regression |
| diffusion | 0.7068 | 0.7158 | 0.7052 | Flips to slight improvement |

Override volume after H3 + shadow:

| Workload | Original Overrides | H3 + Shadow Overrides | Reduction |
|---|---:|---:|---:|
| matmul | 121,328 | 2,437 | 98.0% |
| decision_tree | 33,829 | 485 | 98.6% |
| transformer | 86,934 | 34,908 | 59.8% |
| diffusion | 26,548 | 11,561 | 56.5% |

### Interpretation

H3 + shadow gives the strongest result. It keeps TAGE trained while also suppressing LLBP when context is not useful. The strongest case is `matmul`, where MPKI improves from original LLBP `0.7565` to `0.6963`, nearly matching the TAGE baseline of `0.6958`.

## Final conclusion

LLBP regression on these ML-style workloads is not mainly caused by a high bad-override rate. Instead, the core issue is that LLBP often remains active when its context signal carries little additional information beyond TAGE.

The per-PC meta-counter makes LLBP selective:

- It allows LLBP to override when LLBP has historically helped that branch.
- It suppresses LLBP when TAGE has historically been better.
- It dramatically reduces unnecessary override volume.
- It recovers most of the lost accuracy on ML-style traces.

The broader lesson is that context-based last-level predictors need runtime usefulness gating. A fixed longest-history-wins or context-hit-based override policy is not robust across diverse workloads.

## Branch guide

Suggested branch organization:

```text
main                    Clean project branch
rerun-three-hypotheses  Original rerun baseline
h2-shadow-update         Shadow TAGE update experiment
h3-meta-counter          Per-PC meta-counter experiment
h3-meta-plus-shadow      Per-PC meta-counter + shadow update ablation
```

## Reproducing the saved result tables

To inspect saved MPKI values:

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
- The saved result logs in `results/hypotheses/` are small enough to keep for reproducibility.
- Any structural predictor change requires rebuilding the simulator before rerunning experiments.
