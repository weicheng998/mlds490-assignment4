# Requirements checklist (from `mlds_assignment4.pdf`, read line by line)

Status: [ ] open, [x] done (with where it is in the work). Re-checked at the end.

## Format and submission (Summary page)
- [ ] R1 Report at most 10 pages, US Letter, 12-pt font, 1-inch margins (checked by `report/check_pdf.py` inside `report/build.sh`)
- [ ] R2 For each part: a description of the solution and the corresponding plots
- [ ] R3 For each part: **edge cases** — what can arise, how handled, how I made sure it is handled correctly
- [ ] R4 For each part: **tests for validating correctness** beyond asking AI — change parameters / problem structure, predict, verify
- [ ] R5 For each part: at least one **non-standard plot**
- [ ] R6 Directions and documentation for how to run validation and test experiments (what each test does, how it validates)
- [ ] R7 Quantitative and convincing evidence (not unit tests / format checks)
- [ ] R8 Answer: "Given an additional 3 months, what other validation tests and experiments would you perform?"
- [ ] R9 Report contains GitHub username, repository name and link to the **public** repository
- [ ] R10 Report contains instructions on how to run the code
- [ ] R11 Labeled and formatted plots for each part
- [ ] R12 Responses to all discussion questions
- [ ] R13 All code used in the GitHub repository

## Overview / setup
- [ ] O1 Image classification on the Federated EMNIST subset, digits only (10 classes), same data as A3
- [ ] O2 Any network architecture (state which one)
- [ ] O3 SGD with mini-batches as the optimizer
- [ ] O4 train_X.npy / train_y.npy split 80% train / 20% validation; test_X.npy / test_y.npy for testing only
- [ ] O5 Test data not used in any part of training or hyperparameter tuning (incl. early stopping, model selection, epoch choice)
- [ ] O6 Metric: macro-averaged F1
- [ ] O7 Tune mini-batch size B in [16, 1024] and hidden-layer activation in {ReLU, sigmoid, tanh} to maximize validation F1

## Part 1 — Genetic Algorithm
- [ ] G1 GA with roulette rule (parent selection), one-point crossover, age-based selection
- [ ] G2 No GA-specific packages
- [ ] G3 Plot: average and highest fitness of the population vs generation
- [ ] G4 Select the vector with the highest fitness in the LAST generation; report the hyperparameters
- [ ] G5 Train on train+validation with those hyperparameters; evaluate on test
- [ ] G6 Plot training F1 vs training epochs (final model)
- [ ] G7 Report the test F1
- [ ] G8 Part 1 edge cases, validation tests, non-standard plot (R3–R5)

## Part 2 — Bayesian Optimization
- [ ] B1 Use the bayesian-optimization package (github.com/bayesian-optimization/BayesianOptimization); tune B and activation
- [ ] B2 Black-box function = validation F1 at convergence of the model trained with (B, activation) (define "convergence")
- [ ] B3 Report the progress output and the final hyperparameter values
- [ ] B4 Train on train+validation with those hyperparameters; evaluate on test
- [ ] B5 Plot training F1 vs training epochs (final model)
- [ ] B6 Report the test F1
- [ ] B7 Compare hyperparameters chosen by GA and BO
- [ ] B8 Briefly discuss pros and cons of the two methods
- [ ] B9 Part 2 edge cases, validation tests, non-standard plot (R3–R5)

## Extra items from the user's instructions (not in the handout)
- [ ] X1 Data files built from A3 data by a script in the repo; digits verified visually; inspection (shapes, range, balance, duplicates, train/test overlap); explained in report
- [ ] X2 CUDA enforced (fail loudly without GPU; `--allow-cpu` only for smoke tests / cheap tests)
- [ ] X3 Seeds, several seeds where it matters, variance shown
- [ ] X4 Fair comparison across B (convergence definition), explained
- [ ] X5 Noise floor measured and compared with config differences
- [ ] X6 Ground-truth landscape (grid) and check GA/BO found the near-optimal region
- [ ] X7 Optimizers tested on synthetic functions with known optimum
- [ ] X8 Roulette with near-equal / zero fitness; encoding edge cases (invalid bits, range, rounding, ties, duplicates)
- [ ] X9 Last partial batch; B larger than a split
- [ ] X10 Final retraining epochs chosen without test set
- [ ] X11 Every evaluation logged (config, seed, F1, epochs, wall time); plots rebuild without retraining
- [ ] X12 README with exact commands for every experiment / test, what each checks, expected result
- [ ] X13 Bayesian-optimization version and int/categorical handling explained and tested
- [ ] X14 Report style: first person, modest, simple words; exact numbers
- [ ] X15 Public repo weicheng998/mlds490-assignment4 pushed; link in report opens
