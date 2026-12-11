
![**Validation of the optimizers on synthetic functions.** (a) GA on a constant function (3000 runs, 60 generations): share of each activation in the final population; dashed = 1/3, bar = exact theory for the 2-bit code with mutation only. (b) GA variants on two F1-like functions with a known optimum (200 runs each): success = regret < 0.001 for the pick of the last generation. (c) BO success rate for 5 functions × 4 BO set-ups and random search (30 runs, 30 evaluations).](../results/figures/fig4_validation.png){width=100%}

# Comparing the GA and the BO

![**GA vs BO vs random search on the measured landscape** (no training: the optimizers query the seed-0 table, and each pick is scored on the unseen seeds {{ind_seeds_text}}). (a) Score of the current pick vs. cost. (b) Non-standard plot: where the 100 picks of each method land (B on the x axis, colour = activation, dot size = number of runs).](../results/figures/fig6_compare.png){width=100%}

**Chosen hyperparameters.** The GA chose {{ga|best|act}}, B = {{ga|best|B}}, and the BO chose {{bo|best|act}},
B = {{bo|best|B}}. {{compare_text}}

**Replay: is this luck?** One live run per method says little, so I re-ran each method 100 times (different
optimizer seeds) on the measured seed-0 landscape, exactly the black box they saw, but looked up instead of trained.
Each pick is scored by its mean F1 on seeds {{ind_seeds_text}}, which no optimizer has seen (Fig. 6). Exhaustive search over all 3027
configurations on seed 0 would pick {{replay|exhaustive_seed0|act}}, B = {{replay|exhaustive_seed0|B}}, scoring
{{replay|exhaustive_seed0|ind:.4f}} on seeds {{ind_seeds_text}} (the median configuration scores {{replay|median_independent:.4f}}).
{{replay_text}}

**Pros and cons.** *GA:* simple, needs no model of the function and handles the categorical gene naturally. Its
population and age structure should make it less sensitive to one lucky noisy value, because it keeps sampling
around good regions (my guess; I did not test this directly). But it needs many evaluations ({{ga|n_unique_trained}} distinct trainings here) and several design choices
(encoding, scaling, lifespan, elite). In my tests, some of these choices introduced a silent bias or lost the best
solution. *BO:* it seemed very sample-efficient here. Here it found the boundary optimum after {{bo|probe_first_best}} probes, and
the GP gives an interpretable picture of the landscape (Fig. 3b). But it depends on the kernel and input scaling
(the package default loses the activation effect), it can get stuck re-proposing one point (repeats in the live
run), and fitting the GP costs time that grows with the number of points (small here). For this small, smooth, nearly
monotone landscape, I would lean towards BO, mainly because it needed far fewer trainings, but I am not sure this
holds for bigger search spaces. Neither method can do much better than the noise floor allows, and both end up
close to exhaustive search. Random search is a surprisingly strong baseline here, except when the optimum is at the
boundary.
