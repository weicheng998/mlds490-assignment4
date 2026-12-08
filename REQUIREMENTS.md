# Requirements checklist (from `mlds_assignment4.pdf`, read line by line)

Status: [ ] open, [x] done (with where it is in the work). Re-checked at the end.

## Format and submission (Summary page)
- [x] R1 Report at most 10 pages, US Letter, 12-pt font, 1-inch margins (checked by `report/check_pdf.py` inside `report/build.sh`) — *build.sh → check_pdf.py: 10 pages, 612×792 pt, 12 pt body, margins inside 1 in*
- [x] R2 For each part: a description of the solution and the corresponding plots — *report §1–§5, Figs. 1–6*
- [x] R3 For each part: **edge cases** — what can arise, how handled, how I made sure it is handled correctly — *report "Edge cases" paragraphs in §2 and §3; batching/B > n in §1, §5*
- [x] R4 For each part: **tests for validating correctness** beyond asking AI — change parameters / problem structure, predict, verify — *report "Tests of the GA/BO", §4 replay, §5 checks*
- [x] R5 For each part: at least one **non-standard plot** — *Fig. 2b genealogy, Fig. 3b GP vs landscape, Fig. 6b pick distribution, Fig. 4c heat map*
- [x] R6 Directions and documentation for how to run validation and test experiments (what each test does, how it validates) — *README "Reproducing everything" + test table (prediction and outcome)*
- [x] R7 Quantitative and convincing evidence (not unit tests / format checks) — *every test reports measured numbers vs a prediction*
- [x] R8 Answer: "Given an additional 3 months, what other validation tests and experiments would you perform?" — *report §6*
- [x] R9 Report contains GitHub username, repository name and link to the **public** repository — *report first lines (username, repo, link)*
- [x] R10 Report contains instructions on how to run the code — *report "How to run" + README*
- [x] R11 Labeled and formatted plots for each part — *Figs. 1–6, labelled panels and axes*
- [x] R12 Responses to all discussion questions — *§4 comparison, pros and cons*
- [x] R13 All code used in the GitHub repository — *pushed to GitHub*

## Overview / setup
- [x] O1 Image classification on the Federated EMNIST subset, digits only (10 classes), same data as A3 — *scripts/build_data.py, report §1*
- [x] O2 Any network architecture (state which one) — *MLP 784–128–10, report §1*
- [x] O3 SGD with mini-batches as the optimizer — *SGD + momentum, mini-batches (train.py)*
- [x] O4 train_X.npy / train_y.npy split 80% train / 20% validation; test_X.npy / test_y.npy for testing only — *data.py stratified 80/20 split*
- [x] O5 Test data not used in any part of training or hyperparameter tuning (incl. early stopping, model selection, epoch choice) — *only final.py reads the test set; final length from validation logs (§5)*
- [x] O6 Metric: macro-averaged F1 — *common.macro_f1, checked vs sklearn*
- [x] O7 Tune mini-batch size B in [16, 1024] and hidden-layer activation in {ReLU, sigmoid, tanh} to maximize validation F1 — *GA and BO search space (ga.py, bo.py)*

## Part 1 — Genetic Algorithm
- [x] G1 GA with roulette rule (parent selection), one-point crossover, age-based selection — *ga.py: roulette, one_point_crossover, age-based replacement*
- [x] G2 No GA-specific packages — *numpy only*
- [x] G3 Plot: average and highest fitness of the population vs generation — *Fig. 2a*
- [x] G4 Select the vector with the highest fitness in the LAST generation; report the hyperparameters — *relu, B = 17 (report §2)*
- [x] G5 Train on train+validation with those hyperparameters; evaluate on test — *final.py --name ga*
- [x] G6 Plot training F1 vs training epochs (final model) — *Fig. 2c*
- [x] G7 Report the test F1 — *0.9740 ± 0.0039 (5 seeds)*
- [x] G8 Part 1 edge cases, validation tests, non-standard plot (R3–R5) — *report §2*

## Part 2 — Bayesian Optimization
- [x] B1 Use the bayesian-optimization package (github.com/bayesian-optimization/BayesianOptimization); tune B and activation — *bayes_opt 3.4.0 (bo.py)*
- [x] B2 Black-box function = validation F1 at convergence of the model trained with (B, activation) (define "convergence") — *report §1 "black box and convergence"*
- [x] B3 Report the progress output and the final hyperparameter values — *report §3 progress + progress.txt, Fig. 3a*
- [x] B4 Train on train+validation with those hyperparameters; evaluate on test — *final.py --name bo*
- [x] B5 Plot training F1 vs training epochs (final model) — *Fig. 3c*
- [x] B6 Report the test F1 — *0.9706 ± 0.0035 (5 seeds)*
- [x] B7 Compare hyperparameters chosen by GA and BO — *report §4*
- [x] B8 Briefly discuss pros and cons of the two methods — *report §4 pros and cons*
- [x] B9 Part 2 edge cases, validation tests, non-standard plot (R3–R5) — *report §3, Fig. 3b, 4c*

## Extra items from the user's instructions (not in the handout)
- [x] X1 Data files built from A3 data by a script in the repo; digits verified visually; inspection (shapes, range, balance, duplicates, train/test overlap); explained in report — *build_data.py, datastats.py, report §1*
- [x] X2 CUDA enforced (fail loudly without GPU; `--allow-cpu` only for smoke tests / cheap tests) — *common.get_device*
- [x] X3 Seeds, several seeds where it matters, variance shown — *landscape seeds, 5 final seeds, Fig. 1b*
- [x] X4 Fair comparison across B (convergence definition), explained — *patience-based convergence, report §1, §5*
- [x] X5 Noise floor measured and compared with config differences — *Fig. 1b, median SD 0.0018*
- [x] X6 Ground-truth landscape (grid) and check GA/BO found the near-optimal region — *sweep.py, replay.py, Fig. 1, Fig. 6*
- [x] X7 Optimizers tested on synthetic functions with known optimum — *validate.py, Fig. 4*
- [x] X8 Roulette with near-equal / zero fitness; encoding edge cases (invalid bits, range, rounding, ties, duplicates) — *validate ga_roulette / ga_encoding / ga_flat*
- [x] X9 Last partial batch; B larger than a split — *validate batching, report §5*
- [x] X10 Final retraining epochs chosen without test set — *final.py --mode rule, report §5*
- [x] X11 Every evaluation logged (config, seed, F1, epochs, wall time); plots rebuild without retraining — *results/evals/*.jsonl, plot.py rebuilds from logs*
- [x] X12 README with exact commands for every experiment / test, what each checks, expected result — *README*
- [x] X13 Bayesian-optimization version and int/categorical handling explained and tested — *report §3, validate bo_scale / bo_synth*
- [x] X14 Report style: first person, modest, simple words; exact numbers — *proofread*
- [x] X15 Public repo weicheng998/mlds490-assignment4 pushed; link in report opens — *https://github.com/weicheng998/mlds490-assignment4 returns 200 (public)*
