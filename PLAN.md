# Plan and decision log

Started Tue 2026-12-08 13:47 CST. Due Fri 2026-12-11 17:00 CST (no late days). Target: report + repo done Thu night.

## Decisions (with reasons)

| # | decision | reason |
|---|---|---|
| D1 | Data: pool all 100 clients, keep labels 0–9, save train_X/y, test_X/y (`scripts/build_data.py`) | handout names these files; no files were posted; A3 data is the stated source; not federated → pool before the split |
| D2 | Remove the 20 exact duplicate copies in the training pool before the split; keep the test set unchanged; report test F1 also without the 5 test images that exactly match training images | a duplicate split across train/val would inflate validation F1; changing the test set would be a choice made on test data |
| D3 | One fixed stratified 80/20 split (seed 0) for everything | the search compares configs, so the split must not change between evaluations |
| D4 | Model: MLP 784 → 128 → 10, input 1 − x, one hidden layer whose activation is tuned | handout: "activation of the hidden layer"; same family as A3; small → thousands of trainings are affordable |
| D5 | SGD, lr 0.05, momentum 0.9, fixed for all configs (only B and act are tuned) | pilot on validation data only (B ∈ {16, 128, 1024}, all acts, lr ∈ {0.02, 0.05}): 0.05 trained every config without divergence and faster than 0.02 (logs/pilot_lr.txt) |
| D6 | Black box = validation macro-F1 of the early-stopping checkpoint (min val loss); stop when val loss has not improved by 1e-4 for 10 epochs; cap 3000 epochs | "F1 at convergence"; a fixed epoch budget would give small B many more updates (Fig. 1c shows how much this changes the landscape); the cap is never hit (checked) |
| D7 | drop_last batches (every update uses exactly B samples), fresh permutation every epoch; B > n → one batch = the whole split | B is then really the batch size; the skipped remainder changes every epoch (tested: `validate batching`) |
| D8 | Training seed 0 inside the black box (deterministic f, cached) ; noise measured separately with seeds 1–2 | GA/BO then optimise a well-defined function; caching makes repeats free; the "independent" score of a pick (seeds 1–2) is not biased by the selection |
| D9 | Train every configuration (3 × 1009) for seeds 0, 1, 2 | the space is small enough (≈ 4 GPU-hours); gives the true landscape and lets me replay GA/BO 100× without training |
| D10 | GA chromosome = ternary activation locus + 10-bit Gray-coded log-scale B | first version used 2 bits + repair; the flat-landscape test showed a drift to ReLU (0.41 instead of 1/3), so I switched |
| D11 | GA survivor selection = age-based (lifespan 3, population 12, 4 children per generation) **plus one elite** | with pure age-based replacement the "best of the last generation" often lost the best config found; on synthetic functions pure age lost to random search, with one elite it beat it (validate ga_ablation) |
| D12 | Roulette on windowed fitness (f − min + 0.1·range) | raw F1 values are all ≈ 0.95 → best/worst selection ratio 1.02 (almost uniform) |
| D13 | BO: bayes_opt 3.4.0, B as float log2 B ∈ [4, 10] (rounded in the objective), act as CategoricalParameter, ARD Matern 2.5, alpha 0.05, UCB κ = 2.576, 5 random + 35 guided probes, allow_duplicate_points | the package's own int B + isotropic kernel loses the activation effect (validate bo_scale, bo_synth); log2 matches how F1 changes with B |
| D14 | Final model: train on train+val for the median best epoch (seeds 0-2) x batches per epoch of train+val ("same number of epochs") | no validation set is left. Planned "same number of steps", but the nested-split check (final --mode rule, validation data only) gave 0.962 vs 0.965 for "same epochs" on both chosen configs, so I switched before any test evaluation |
| D16 | Keep patience 10 as the black-box definition after the patience-50 check | GA/BO had already optimised it; the optimum is the same under patience 50; the bias (against large B / sigmoid) is reported |
| D15 | Final test F1 over 5 training seeds; report mean ± SD and seed 0 | the test F1 of one seed is noisy (≈ 0.003 SD on validation) |

## Compute
deepdish1 (GTX 1080, GPUs 0, 1, 2, 3), deepdish4 (RTX A6000). deepdish2 GPU 3 fails CUDA init; deepdish3 was fully
busy; deepdish5 (Blackwell) is not supported by the cu126 build. Several processes share one GPU (the model is tiny,
the run time is launch-bound).
