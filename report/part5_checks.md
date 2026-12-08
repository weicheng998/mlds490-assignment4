
# Checks of the black box and of the final training

![**Checks on the real task.** (a) Same training runs, stopping rule replayed with patience 10 (used) and 50; colour = activation; band = ±1 seed SD. (b) F1 vs B when the learning rate grows with B (lr = 0.05·B/64, solid) compared with the fixed lr 0.05 (dashed, landscape). (c) Validation F1 (5 seeds, mean ± SD) for three ways to decide the training length; "same # steps" is the rule I use for the final models.](../results/figures/fig5_checks.png){width=100%}

**Is "convergence" really converged?** I retrained 75 configurations (25 log-spaced B × 3 activations, seed 0) with
patience 50 instead of 10. Because the stopping rule only looks at the logged curve, I can replay patience 10 on the
*same* run. The F1 changed in {{val|patience|frac_changed:.0%}} of the configurations. The mean change was
{{val|patience|mean_gain_p50_minus_p10:+.4f}} (max {{val|patience|max_gain:+.4f}}), which is small compared with
the seed SD of {{noise_sd_median:.4f}}. The ranking stayed almost the same (Spearman
{{val|patience|spearman_p10_p50:.3f}}). Training took {{val|patience|mean_epochs_p50:.0f}} instead of
{{val|patience|mean_epochs_p10:.0f}} epochs on average (Fig. 5a). So I think patience 10 is close enough to
convergence for this comparison.

**Why does small B win?** My hypothesis was that the SGD noise scale lr/B acts as a regulariser. If that is true, then
scaling lr with B (so lr/B is constant) should remove most of the small-B advantage. Fig. 5b fits this picture only
partly: {{lrscale_text}} I am not fully sure how to read this. One possible reason is that with lr $\propto$ B the large-B
runs get a very large step size (lr = 0.8 at B = 1024), which may cost something on its own.

**How long to train the final model (no validation set left).** I decided this with a simulation that does not
touch the test set. I split the 80% training part again (80/20, another seed) and early-stopped on this inner split to
get a length. Then I trained on the whole 80% part for the same number of SGD *steps*, or for the same number of
*epochs* (25% more steps), and scored both on the real validation set (5 seeds, both chosen configs; Fig. 5c):
{{rule_text}} I had predicted that both rules would be within one seed SD of early stopping. **That was wrong for
"same steps"**, and "same epochs" was better for both configs. I think there are two reasons. First, early stopping on
the smaller inner split stops early. Second, the early-stopping reference is a bit optimistic, because it picks its
checkpoint on the same validation set it is scored on. So the final models train for the median best epoch of seeds 0–2
(from the logs) times the number of batches per epoch on train + validation. The SD of 0.003–0.006 between seeds also
tells me that one final model's F1 depends on where training happens to stop, so I report the mean of 5 seeds.

**Reproducibility and hardware.** Every configuration that both a live search and the landscape trained with seed 0
({{live_vs_table|n}} pairs) can be compared. {{live_vs_table|n_identical}} were bit-identical, including
{{live_vs_table|n_cross_gpu_identical}} of {{live_vs_table|n_cross_gpu}} pairs computed on *different* GPU models.
The largest difference was {{live_vs_table|max_abs_diff:.4f}}, below the seed SD. *Batching:* with B = 1000 on
7597 samples, all {{val|batching|steps_per_epoch}} batches per epoch had exactly 1000 samples. Over 200 epochs every
sample was used {{val|batching|uses_min}}–{{val|batching|uses_max}} times (mean {{val|batching|uses_mean:.1f}}, SD
{{val|batching|uses_sd:.2f}} vs. Binomial {{val|batching|binomial_sd:.2f}}). With B > n, the run used one batch of
the whole split.
