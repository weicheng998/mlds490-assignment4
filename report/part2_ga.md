
![**The measured landscape** (validation macro-F1 of all 3027 configurations). (a) Dots: seed 0, the function GA and BO optimise; lines: mean over seeds, smoothed over neighbouring B. (b) Seed-to-seed SD (the noise floor). (c) The same mean (solid) next to the F1 after a fixed budget of 10 epochs (dotted).](../results/figures/fig1_landscape.png){width=100%}

**What the landscape says.** In my runs, F1 tends to go down as B grows, for every activation. ReLU is usually best and sigmoid usually worst. The
best {{n_seeds}}-seed mean is {{landscape_best_mean3|f1:.4f}} ({{landscape_best_mean3|act}}, B = {{landscape_best_mean3|B}}).
The typical seed-to-seed SD is {{noise_sd_median:.4f}}. That is about as large as the F1 difference between
neighbouring B values, but much smaller than the gap between B ≤ 32 and B ≥ 512 (ReLU:
{{f1_smallB_largeB|relu|small:.4f}} vs {{f1_smallB_largeB|relu|large:.4f}}). Only {{n_within_noise_of_best}}
configurations have a {{n_seeds}}-seed mean within the noise of the best one (all ReLU, B ≤ {{within_noise_maxB_relu}}).
So I think the "best region" is fairly clear, but the "best single B" is not. Figure 1c suggests why the convergence rule
matters: after 10 epochs, small B is much further ahead (ReLU {{f1_ep10_smallB_largeB|relu|small:.4f}} vs
{{f1_ep10_smallB_largeB|relu|large:.4f}}). My guess is that small B still wins at convergence because the SGD
noise ($\propto$ lr/B) acts like a regulariser. §5 tests this guess.

# Part 1: Genetic Algorithm

**My definition** (`automl/ga.py`, numpy only). *Chromosome:* 11 loci, $[A\,|\,g_9 \dots g_0]$. $A\in\{0,1,2\}$ is
the activation (ReLU, sigmoid, tanh). $g$ is a 10-bit Gray code of $v\in\{0..1023\}$, mapped on a log scale
$B=\text{round}(16\cdot 64^{v/1023})$. So $v=0$ gives exactly 16 and $v=1023$ gives exactly 1024, and every bit
pattern is valid. Gray code means a one-bit mutation can move B by one step. *Parent selection:* the roulette rule
with $P(i)=w_i/\sum w$. I use windowed weights $w_i=f_i-\min f+0.1(\max f-\min f)$, because all F1 values are near
0.95. With raw F1 the best individual would be only {{val|ga_roulette|near_equal_raw_best_over_worst:.3f}}× as likely
to be picked as the worst one, which seemed to me like very little selection pressure. With equal fitness the wheel is uniform.
*One-point crossover* (rate 0.9) cuts between two loci, at a cut chosen uniformly from 1–10. *Mutation:* each locus
changes with probability 1/11 (a bit flips; $A$ moves to one of the other two values). *Age-based selection:*
population 12, lifespan 3. In each generation everybody gets one year older, the 4 oldest die and 4 children take
their place. Survival does not depend on fitness. The initial ages are 0, 1, 2 (4 each), so ages never tie.
*One elite:* the current best individual does not die of old age (the next oldest dies instead). I added the
elite after a test failed (see below). I run 30 generations: 12 + 30 × 4 = 132 evaluations, of which
{{ga|n_unique_trained}} are distinct configurations that were really trained.

![**GA, live run on the real black box.** (a) Average and highest fitness of the population per generation (solid: my GA with one elite; dashed: pure age-based, same seed). (b) Non-standard plot: the genealogy. Every dot is an individual alive in that generation (colour = activation, size = age, opacity = fitness); grey lines join parents to children. (c) Training F1 per epoch of the final model (train + validation data), 5 training seeds, with each seed's test F1.](../results/figures/fig2_ga.png){width=100%}

**Result.** The best individual of the last generation is **{{ga|best|act}}, B = {{ga|best|B}}** (validation F1
{{ga|best|fitness:.4f}} on seed 0). Its {{n_seeds}}-seed mean in the landscape is {{ga|best_mean3:.4f}}. Highest fitness
rose from {{ga|gen0_max:.4f}} (generation 0) to {{ga|last_max:.4f}}, and the population mean from
{{ga|gen0_mean:.4f}} to {{ga|last_mean:.4f}} (Fig. 2a). In the pure age-based run the highest fitness goes *down*
at times: it seems the best individual grew old and died. Fig. 2b shows how the population moves to small B, first with tanh and later
with ReLU. Trained on train + validation for {{final|final_ga|steps}} SGD steps (the rule is in §5), the model reaches a
test macro-F1 of **{{final|final_ga|test_f1_mean:.4f}} ± {{final|final_ga|test_f1_sd:.4f}}** (mean ± SD over 5
training seeds; seed 0: {{final|final_ga|rows|0|test_f1:.4f}}).

**Edge cases and how I handled them.** (1) *Roulette with near-equal fitness*: windowing (above). With all-equal or
all-zero fitness I use a uniform wheel, and a NaN fitness is set to the minimum (tested: zero weight never picked in
200k spins; frequencies match $w/\sum w$, χ² p = {{val|ga_roulette|chi2_p:.2f}}). (2) *Invalid bit patterns*: my
first version coded the activation with 2 bits and *repaired* the unused code 11 by a uniform redraw. Every single
chromosome looked fine, but the flat-landscape test below showed this creates a drift towards ReLU. Now the
activation is one 3-valued locus, so invalid patterns cannot occur. (3) *Range and rounding of B*: every 10-bit code
decodes to an integer in [16, 1024]. Both ends are reachable. {{val|ga_encoding|n_reachable_B}} different B values
are reachable, and any B lies within {{val|ga_encoding|max_rel_error_unreachable_B:.2%}} of a reachable one. (4)
*Duplicates*: identical or equivalent chromosomes are allowed in the population. They cost no training (cache), but
they lower diversity, so I log the number of distinct phenotypes per generation. (5) *Ties*: the age ordering has no
ties by construction; a fitness tie in the final pick goes to the lower id. (6) *Self-mating*: if the wheel picks the
same parent twice, the child is a mutated copy.

**Tests of the GA** (`python -m automl.validate`; Fig. 4a–b).
*Flat landscape (searching for operator bias).* With constant fitness, selection is uniform, so I expected a correct GA to
keep every gene uniform. I took one random individual from each of 3000 runs (60 generations each). With my 3-valued
locus the activation shares are {{val|ga_flat|results|ternary act locus (default)|act_freq}} (χ² p =
{{val|ga_flat|results|ternary act locus (default)|act_chi2_p:.2f}}), and the B-code is uniform
(p = {{val|ga_flat|results|ternary act locus (default)|v_chi2_p:.2f}}). With the first, 2-bit version ReLU drifted
to {{val|ga_flat|results|bits2 act code + repair (first version)|act_freq|0:.3f}}
(p = {{val|ga_flat|results|bits2 act code + repair (first version)|act_chi2_p:.0e}}). For mutation only, I can
compute the stationary law of the activation exactly (a 3-state Markov chain). The prediction was
{{val|ga_flat|bits2_mutation_only_stationary_theory|0:.3f}} for ReLU, and I measured
{{val|ga_flat|results|bits2, mutation only (pc=0)|act_freq|0:.3f}} (after 60 generations, starting from 1/3).
I would probably not have noticed this bug on the real task, where ReLU *is* best.
*Moving optimum.* On F1-like functions $f=0.965+\text{off}(A)-0.002(\log_2 B-\log_2 B^*)^2$ with
$B^*\in\{16,45,200,700,1024\}$ and the best activation changed each time, the pick seems to follow the optimum. Over 40 runs
per case, the worst median error is {{val|ga_track|worst_median_log2_err:.3f}} in $\log_2 B$ and the activation is
right in at least {{val|ga_track|min_act_correct:.0%}} of runs, also at the boundaries B = 16 and 1024.
*Age rule.* In 50 runs without the elite, every individual that died had lived exactly 3 generations (initial ones
1–3, as planned). A "super-fit" individual (fitness 1.0 among 0.95s) also died on schedule; with the elite it
survived all 12 generations.
*Ablations versus random search* (200 runs each, two F1-like functions; Fig. 4b). My first prediction was that the
pure age-based GA beats random search with the same number of distinct evaluations. **It did not**: on the sharp
peak its success rate (regret < 0.001) was {{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA pure age-based (no elite)|success:.2f}},
against {{val|ga_ablation|results|sharp peak (c=0.05), no noise|random search|success:.2f}} for random
search. It *had* found the optimum ({{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA pure age-based (no elite)|success_best_ever:.2f}}
if I count the best ever), but the handout's rule "best of the last generation" lost it to old age. With one elite:
{{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA default (age + 1 elite)|success:.2f}} (Mann-Whitney
p = {{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA default (age + 1 elite)|vs_random_mannwhitney_p_less:.0e}}
vs random), and on the smooth noisy function {{val|ga_ablation|results|smooth bowl, noise 0.002|GA default (age + 1 elite)|success:.2f}}
vs {{val|ga_ablation|results|smooth bowl, noise 0.002|random search|success:.2f}}
(p = {{val|ga_ablation|results|smooth bowl, noise 0.002|GA default (age + 1 elite)|vs_random_mannwhitney_p_less:.3f}}).
Without mutation the final population collapses to (on average) {{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA no mutation|final_unique_pheno:.1f}}
distinct configs and success drops to {{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA no mutation|success:.2f}}.
One more surprise: with the elite, *uniform* parent choice (no roulette at all) is only a bit worse
({{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA uniform parents (no roulette)|success:.2f}}). The
roulette does concentrate the population (final mean fitness
{{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA default (age + 1 elite)|final_pop_mean_fitness:.3f}} vs
{{val|ga_ablation|results|sharp peak (c=0.05), no noise|GA uniform parents (no roulette)|final_pop_mean_fitness:.3f}}),
but in this tiny space, it looks like "elite + mutation" already does most of the work. Removing crossover changed little. My
guess is that this is because there are only two genes, so crossover has little to mix.
