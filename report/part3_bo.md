
# Part 2: Bayesian Optimization

**Setup** (`automl/bo.py`). I use `bayesian-optimization` **3.4.0** (`bayes_opt`). Version 3 supports non-float
parameters, but it warns that they are "experimental". An `int` parameter is suggested as a float, and the package
rounds it inside the kernel and before calling my function. A categorical parameter is one-hot encoded, and the kernel
sees the arg-max one-hot vector, so the GP only ever sees valid categories. I read the code and tested both
(Fig. 4c, below). One thing I worried about: the package's default GP is a Matern-2.5 kernel with **one isotropic
length scale** and no input scaling. With the native `int` B, one axis runs over 16–1024 while each one-hot axis is
0/1. My choices are: (1) B enters as a float $x=\log_2 B\in[4,10]$, and the objective uses
$B=\text{round}(2^x)$, because F1 changes roughly linearly in $\log B$ (Fig. 1a); (2) the activation is a
`CategoricalParameter`; (3) an ARD Matern-2.5 kernel (one length scale per input); (4) GP noise $\alpha=0.05$ (in
normalised-$y$ units, because the package uses `normalize_y=True`), since the seed-0 function is rugged;
(5) UCB with κ = 2.576 (package default), 5 random + 35 guided probes. `allow_duplicate_points=True` is needed,
because nearby $x$ values round to the same B, and repeats are free (cache).

![**BO, live run.** (a) Progress: B of each probe (colour = activation, × = repeat of an earlier configuration) and the best F1 so far (black line, right axis). (b) The GP at the end (mean ± 2 sd) against the measured landscape (dashed: mean over seeds), dots = probes. (c) Training F1 per epoch of the final model, 5 training seeds.](../results/figures/fig3_bo.png){width=100%}

**Progress output** (the package's table is in `results/search/bo_s0/progress.txt`). The probes in order (act, B,
F1) are: {{bo_progress_text}}. The best value was found at probe {{bo|probe_first_best}}, and after that UCB kept
proposing the same point. Only {{bo|n_unique}} of {{bo|n_probes}} probes were distinct configurations. The fitted
length scales are {{bo_ls_text}} (for $\log_2 B$ and the three one-hot columns).

**Result.** BO selects **{{bo|best|act}}, B = {{bo|best|B}}** (validation F1 {{bo|best|fitness:.4f}} on seed 0;
{{n_seeds}}-seed mean {{bo|best_mean3:.4f}}). The final model (train + validation, {{final|final_bo|steps}} SGD steps) has a
test macro-F1 of **{{final|final_bo|test_f1_mean:.4f}} ± {{final|final_bo|test_f1_sd:.4f}}** (5 seeds; seed 0:
{{final|final_bo|rows|0|test_f1:.4f}}).

**Edge cases.** (1) *Integer B from a continuous optimizer*: rounding inside the objective; all proposals in all tests
were valid integers in [16, 1024] and valid categories. (2) *Repeats*: they are allowed and cached, but they waste
budget. In the live run, {{bo|n_probes}} − {{bo|n_unique}} probes were repeats. I count cost as *distinct* trainings
when I compare methods. (3) *Optimum on the boundary*: the real optimum is at B ≈ 16 (the edge of the box), which is
hard for methods that search the inside. I tested this case explicitly (below). (4) *Scale mismatch and noise*:
see the setup and the tests below. (5) *Reproducibility*: rerunning the BO on my laptop with the logged values (same
random state) reproduced {{bo|offline_replay_same_probes}}/{{bo|n_probes}} of the live probes exactly.

**Tests of the BO.** *GP sanity* (8 known points): with $\alpha\approx0$ the GP passes through the data (max error
{{val|bo_gp|max_fit_err_alpha_1e6:.0e}}, std there ≤ {{val|bo_gp|std_at_data_max:.0e}}), and α = 0.5 smooths it
(error {{val|bo_gp|max_fit_err_alpha_05:.4f}}). UCB with κ = 0 proposes the arg-max of the GP mean
({{val|bo_gp|suggest_kappa0}}), and κ = 1000 proposes the arg-max of the std ({{val|bo_gp|suggest_kappa1000}}),
which is what the formula $\mu+\kappa\sigma$ predicts. *Scale test:* the true ReLU − sigmoid gap is 0.020 at every B. With
raw int B and the package kernel, the fitted length scale collapses to
{{val|bo_scale|results|int B + package kernel|length_scale|0}}. The GP then predicts the same value for every
activation at an unseen B (gap {{val|bo_scale|results|int B + package kernel|pred_relu_minus_sigmoid:.3f}}).
With $\log_2 B$ + ARD it predicts {{val|bo_scale|results|log2 B + ARD (mine)|pred_relu_minus_sigmoid:.3f}}. My
guess had been the opposite failure (a very *long* length scale), but in both cases the activation
information seems to be lost. *Synthetic functions with a known optimum* (30 runs × 30 evaluations; Fig. 4c): my setup reached
success 1.00 on the interior, boundary (B* = 16) and "activation-only" functions, and
{{val|bo_synth|results|bowl B*=200 + noise 0.002|BO mine (log2 B, ARD, alpha 0.05)|success:.2f}} with noise
(package default: {{val|bo_synth|results|bowl B*=200 + noise 0.002|BO package default (int B, iso, alpha 1e-6)|success:.2f}};
random search: {{val|bo_synth|results|bowl B*=200 + noise 0.002|random search|success:.2f}}). Random search struggles with
the boundary optimum ({{val|bo_synth|results|boundary B*=16|random search|success:.2f}}), while BO did not in these runs.
*Shuffled-label control:* with the training labels permuted, BO's best validation F1 was
{{val|shuffled|f1_max:.3f}} (all {{val|shuffled|n_evals}} trainings ≤ {{val|shuffled|f1_max:.3f}}, chance level). This
suggests that the search does not "find" signal where there is none, and I did not see signs of validation information leaking into training.
