# MLDS 490 — Assignment 4: AutoML (Genetic Algorithm and Bayesian Optimization)

Author: Weicheng (GitHub `weicheng998`) · Repository: https://github.com/weicheng998/mlds490-assignment4 ·
Report: [`report/report.pdf`](report/report.pdf)

I tune the mini-batch size B ∈ [16, 1024] and the hidden activation ∈ {ReLU, sigmoid, tanh} of a one-hidden-layer
MLP (784 → 128 → 10) trained by mini-batch SGD on the digit subset (labels 0–9) of the Assignment 3 FEMNIST data.
The fitness is the validation macro-F1 at convergence. Part 1 is a Genetic Algorithm written from scratch
(`automl/ga.py`); Part 2 uses the `bayesian-optimization` package 3.4.0 (`automl/bo.py`). Because the search space is
small (3 × 1009 configurations), I also trained **every** configuration with 5 seeds (the "landscape", 15,135 runs), which lets
me check whether the GA and the BO really found the good region. Main numbers are in `results/summary.json`
and in the report.

Requirements checklist: `REQUIREMENTS.md`. Decisions and their reasons: `PLAN.md`.

## Setup

```bash
conda activate myenv                       # deepdish: Python 3.11, PyTorch 2.14.1+cu126
pip install -r requirements.txt            # numpy, scipy, scikit-learn, matplotlib, bayesian-optimization==3.4.0, pdfplumber
python scripts/build_data.py --a3 <path to assignment_3/data> --out data   # makes data/train_X.npy ... test_y.npy
```

**Data.** No separate files were posted for this assignment; the handout says it is the same data as Assignment 3.
`scripts/build_data.py` pools the 100 clients' training data (this assignment is not federated), keeps labels 0–9
(checked visually: `results/figures/data_samples.png`) and writes `train_X.npy` (9,517 × 28 × 28), `train_y.npy`,
`test_X.npy` (1,049 × 28 × 28), `test_y.npy`. The data files are not in the repository.
`automl/data.py` then removes 20 exact duplicate copies inside the training pool (none with a conflicting label) and
makes one fixed, stratified 80/20 train/validation split (7,597 / 1,900). Only `automl/final.py` reads the test set,
and only after the final models are trained.

**CUDA is enforced.** `automl.train`, `automl.sweep`, `automl.search`, `automl.final` and `automl.gputests` stop with
an error when no GPU is visible, and also when more than one GPU is visible (set `CUDA_VISIBLE_DEVICES` to one card).
`--allow-cpu` exists only for local smoke tests. `automl.validate`, `automl.replay`, `automl.datastats` and
`automl.plot` do not train the real model (synthetic functions, lookups in the logged landscape, plotting), so they
run on a laptop CPU; `automl.validate --tests batching` trains a tiny model on random data on the CPU.

## Code

```
automl/common.py     CUDA check, determinism, the MLP (input inverted to 1 - x), macro-F1, JSONL logging
automl/data.py       loading, exact-duplicate removal, fixed stratified 80/20 split; load_test (used only by final.py)
automl/train.py      the black box: SGD (lr 0.05, momentum 0.9) until the validation loss stops improving
                     (patience 10 epochs), F1 of the early-stopping checkpoint; Evaluator = cached, logged f(B, act, seed)
automl/ga.py         Genetic Algorithm from scratch: roulette, one-point crossover, mutation, age-based replacement (+1 elite)
automl/bo.py         Bayesian Optimization with bayes_opt 3.4.0: log2 B (float) + categorical act, ARD Matern kernel
automl/search.py     run GA or BO on the real black box (GPU), resumable -> results/search/<name>/
automl/sweep.py      the landscape: all 3027 configs x seeds, sharded, resumable -> results/evals/table_*.jsonl
automl/final.py      final-length rule check (validation only) and final training on train+val -> test F1
automl/validate.py   synthetic / operator / GP / batching / metric tests -> results/validation/*.json
automl/gputests.py   real-task tests that need training: patience, shuffled labels, lr scaling
automl/replay.py     GA/BO/random search re-run 100x on the measured landscape (lookup, no training)
automl/datastats.py  data inspection -> results/data/stats.json
automl/plot.py       all figures -> results/figures/, all reported numbers -> results/summary.json
report/              part*.md (text with {{placeholders}}), build.py, build.sh, check_pdf.py -> report.pdf
scripts/             build_data.py, launch_table.sh, remote.sh, sync_up.sh, sync_down.sh
```

Every training run is appended to a JSONL log (config, seed, F1, epochs, steps, wall time, GPU, per-epoch curves):
`results/evals/live_*.jsonl` (GA/BO runs), `table_*.jsonl` (landscape), `patience50/shuffled/lrscale.jsonl` (tests).
A compact copy of the landscape is in `results/landscape/table.csv`. The large JSONL files are not in git (size);
`table.csv`, the search histories, all `results/validation/*.json`, `results/final/*.json` and `summary.json` are.
A restarted GA/BO run with the same `--name` replays its logged evaluations, so a crashed run resumes for free.

## Reproducing everything (from the repository root on a deepdish node)

```bash
python -m automl.datastats                                              # 1. data checks + sample figure (no GPU)
# 2. the landscape: all 3 x 1009 configs, seeds 0,1,2 then 3,4 (any number of shards/GPUs; finished jobs are skipped)
bash scripts/launch_table.sh 0,1,2 20 0:0,0:1,0:2,0:3                   #    shards 0-3 on GPU 0 of this host, etc.
bash scripts/launch_table.sh 3,4 20 0:0,0:1,0:2,0:3                     #    then seeds 3,4 the same way
# 3. Part 1 and Part 2 on the real black box (training seed 0)
CUDA_VISIBLE_DEVICES=0 python -m automl.search --method ga --name ga_s0 --seed 0
CUDA_VISIBLE_DEVICES=0 python -m automl.search --method ga --name gapure_s0 --cache ga_s0 --seed 0 --no-elite
CUDA_VISIBLE_DEVICES=0 python -m automl.search --method bo --name bo_s0 --seed 0
# 4. final-length rule check (validation only), then final models on train+val and the test F1
CUDA_VISIBLE_DEVICES=0 python -m automl.final --mode rule  --B <B> --act <act> --seeds 0,1,2,3,4
CUDA_VISIBLE_DEVICES=0 python -m automl.final --mode final --B <B> --act <act> --seeds 0,1,2,3,4 --rule epochs --name ga   # and --name bo
# 5. validation experiments
CUDA_VISIBLE_DEVICES=0 python -m automl.gputests --tests patience,shuffled,lrscale
python -m automl.validate --tests all                                   # CPU, ~5 min with 10 processes
python -m automl.replay --runs 100                                      # CPU, needs the landscape
# 6. figures, numbers, report
python -m automl.plot && bash report/build.sh                           # build.sh fails if the PDF breaks the format rules
```

Laptop ↔ cluster: `scripts/sync_up.sh` (code + data), `scripts/remote.sh <host> <log> <cmd>` (detached start),
`scripts/sync_down.sh` (results, logs).

## Validation tests: what each one checks and what I expected

Run one test with `python -m automl.validate --tests <name>` or `python -m automl.gputests --tests <name>` (names as in the first column). "Prediction" was written before the run. Where a prediction failed, the report says so and what I changed.

| test (command) | what it does | prediction (expected result) | outcome |
|---|---|---|---|
| `validate roulette` | 200k spins on known weights; all-zero, single-nonzero and NaN fitness; selection pressure for 12 F1 values in [0.950, 0.968] | frequencies = w/Σw (χ² p > 0.01); zero weight never picked; all-zero → uniform; raw F1 → best/worst ≈ 1.02 (no pressure), window → 11 | passed |
| `validate encoding` | all 2^10 B codes, Gray adjacency, round trips, repair of the invalid 2-bit act code | every code valid, B ∈ [16, 1024] incl. both ends; any B within 0.4 % of a reachable one; act 1/3 each after repair | passed |
| `validate ga_flat` | GA on a constant function, 3000 runs × 60 generations, one individual per run | no drift: act 1/3 each, B code uniform. (2-bit act code: drifts to ReLU — this test found that bias) | ternary code: passed (p = 0.67). 2-bit code: ReLU 0.409 (p = 1.5e-18), so I switched to the ternary code |
| `validate ga_track` | move the optimum (B* ∈ {16, 45, 200, 700, 1024}, best act varies), 40 runs each | pick follows: median \|log2 B − log2 B*\| < 0.3, right act > 90 %, also at the boundaries | passed (worst median log2 error 0.039, act 100 %) |
| `validate ga_age` | lifetimes of all individuals; a "super-fit" individual | every individual lives exactly 3 generations (pure age); only the elite can live longer | passed |
| `validate ga_ablation` | 200 runs per variant on two F1-like functions: default, pure age, raw roulette, uniform parents, no mutation, no crossover; random search with the same number of distinct evaluations | default beats random search; no mutation collapses diversity; uniform parents worse than roulette | partly failed: pure age-based GA lost to random search (0.335 vs 0.605), so I added one elite; raw roulette ≈ window once the elite is there |
| `validate bo_synth` | 5 synthetic functions (interior / boundary optimum, activation-only, noisy) × 4 BO variants + random, 30 runs | my BO ≥ package default ≥ random; all proposals valid integers / categories | passed (noisy: mine 0.83, package default 0.73, random 0.50) |
| `validate bo_gp` | GP on 8 known points; UCB with κ = 0 vs κ = 1000 | interpolates (error ≈ 0) with α ≈ 0; κ = 0 → argmax of mean; κ = 1000 → argmax of std | passed |
| `validate bo_scale` | activation effect 0.02 at every B; GP with raw int B + package kernel vs log2 B + ARD | package kernel loses the activation effect; mine recovers ≈ 0.02 | passed (package kernel gap 0.000, mine 0.020) |
| `validate batching` | count how often each sample is used (B = 1000, n = 7597, 200 epochs); B > n; B = n | all batches exactly B; uses ≈ 184 ± Binomial SD; B > n → one full batch | passed (SD 3.83 vs Binomial 3.81) |
| `validate metric` | own macro-F1 vs sklearn on 300 random cases incl. missing classes | identical (≤ 1e-12) | passed (max diff 2.8e-17) |
| `gputests shuffled` | BO + random configs with shuffled training labels | every F1 ≲ 0.1 (chance); nothing "found" | passed (max F1 0.086) |
| `gputests patience` | 75 configs with patience 50; replay the stopping rule with patience 5…50 | F1 with patience 10 ≈ patience 50 (difference ≪ seed SD), ranking kept | partly failed: mean gain +0.002, but up to +0.011 at large B / sigmoid; best config unchanged |
| `gputests lrscale` | lr ∝ B (constant lr/B) | the small-B advantage shrinks (flatter F1 vs B) | passed (curve flat, 0 diverged) |
| `final --mode rule` | nested split: train length chosen without a validation set (same steps / same epochs) vs early stopping | all within seed noise | failed for 'same steps' (−0.006); 'same epochs' closer, so I use it |
| `replay` | GA/BO/random 100× on the measured landscape, picks scored on the unseen complete seeds (seeds 1–4) | GA and BO picks in the top few % of all 3027 configs and ≥ random search at equal cost | passed: mean score on seeds 1–4: GA 0.9690, BO 0.9684 (both ≥ 99.9th percentile), random search 0.9611 (40) / 0.9625 (80) |
