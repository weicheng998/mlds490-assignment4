
# With three more months: other tests and experiments

1. **Noise-aware search.** My black box fixes the training seed, so GA and BO optimise one noisy realisation. I would
   compare this with re-sampling (each evaluation = mean of k seeds) and with a GP that has a learned noise term, at
   equal GPU cost. I would also measure how often each method picks a configuration that is *not* in the "within-noise"
   set.
2. **A harder space.** Here, 3 × 1009 points and a nearly monotone landscape make random search strong. I would add
   learning rate, momentum, width and depth (a space too big for a full grid). Then I would check whether the GA's
   crossover and the BO's model start to help, using a cheap proxy task with a known optimum.
3. **Statistics of the optimizers on the real task.** I would run 20+ *live* GA and BO runs (not only replays), check
   whether the replay predicts their outcomes, and add confidence intervals for "regret vs. GPU time".
4. **GA design.** I would compare tournament and rank selection with windowed roulette, other lifespans (2–6),
   population sizes and mutation rates, and steady-state vs. generational variants. I would also measure takeover
   time under pure selection against the theory.
5. **BO design.** I would try a BO that refuses repeats or adds a repeat penalty, EI/PI with tuned ξ, input warping,
   a categorical kernel (e.g. Hamming), batch BO on several GPUs, and multi-fidelity BO (few epochs first, as in
   Hyperband/BOHB), with a test that it ranks configurations like the full runs do.
6. **Generalisation of the choice.** I would test the chosen B and activation with other splits (k-fold), with
   per-client splits (closer to how FEMNIST is meant to be used), and on the 62-class task. I would check whether
   "small B + ReLU" still wins and whether the gap to the test set stays small.
