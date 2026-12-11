
# Checks of the black box and of the final training

![**Checks on the real task.** (a) Same training runs, stopping rule replayed with patience 10 (used) and 50; colour = activation; band = ±1 seed SD. (b) F1 vs B when the learning rate grows with B (lr = 0.05·B/64, solid, 2 seeds) compared with the fixed lr 0.05 (dashed, landscape). (c) Validation F1 (5 seeds, mean ± SD) for three ways to decide the training length; "same # epochs" is the rule I use for the final models.](../results/figures/fig5_checks.png){width=100%}

**Is "convergence" really converged?** I retrained 75 configurations (25 log-spaced B × 3 activations, seed 0) with
patience 50 instead of 10. The stopping rule only looks at the logged curve, so I can replay patience 10 on the *same*
run. I had predicted that the difference would be much smaller than the seed SD. **This was only partly true.** The
mean gain is {{val|patience|mean_gain_p50_minus_p10:+.4f}} (max {{val|patience|max_gain:+.4f}}; Spearman
{{val|patience|spearman_p10_p50:.2f}}), and it is not spread evenly (Fig. 5a). For ReLU and tanh with B ≤ 91,
{{patience_analysis|n_zero_gain_relu_tanh_B_le_91}} of {{patience_analysis|n_relu_tanh_B_le_91}} configurations did not
change at all. The gain is concentrated in large B ({{patience_analysis|gain_largeB:+.4f}} for B ≥ 512 vs
{{patience_analysis|gain_smallB:+.4f}} for B ≤ 45) and in sigmoid ({{patience_analysis|gain_by_act|sigmoid:+.4f}}).
These are the slow learners, whose validation loss can stay flat for 10 epochs and then improve again. So I think my
black box probably makes the slope against large B (and sigmoid) somewhat steeper than it really is. The best configuration did
not change: with patience 50 the best is still {{patience_analysis|best_p50|act}}, B = {{patience_analysis|best_p50|B}}
(F1 {{patience_analysis|best_p50|f1:.4f}}; next {{patience_analysis|second_p50|act}}, B =
{{patience_analysis|second_p50|B}}). I kept patience 10 as the definition, because GA and BO had already optimised
it, but I think the *size* of the small-B advantage in Fig. 1 is a bit overstated.

**Why does small B win?** My hypothesis was that the SGD noise scale lr/B acts as a regulariser. If that is true,
scaling lr with B (lr = 0.05·B/64, so lr/B is the same for every B) should remove most of the small-B advantage.
Fig. 5b (2 seeds per point) seems to agree with this: {{lrscale_text}} The curves are roughly flat, and B = 16 is now *worse*
than with the fixed lr, because its lr drops to 0.0125. So my current interpretation is that "small B wins" here mostly means "a larger lr/B
wins" for this fixed learning rate. If this is right, tuning B with a fixed lr is partly tuning the noise scale. This rests on only 2
seeds per point, so I see it as a hint, not a proof.

**How long to train the final model (no validation set left).** I decided this with a simulation that does not
touch the test set. I split the 80% training part again (80/20, another seed) and early-stopped on this inner split to
get a length. Then I trained on the whole 80% part for the same number of SGD *steps*, or for the same number of
*epochs* (25% more steps), and scored both on the real validation set (5 seeds, both chosen configs; Fig. 5c):
{{rule_text}} I had predicted that both rules would be within one seed SD of early stopping. **That was wrong for
"same steps"**, and "same epochs" was better for both configs. I am not fully sure why, but I have two guesses. First, early stopping on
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
