
# Setup: data, model and the black-box function

**Data.** The handout says the data is the same as in Assignment 3 and no new files were posted, so
`scripts/build_data.py` builds `train_X.npy`, `train_y.npy`, `test_X.npy` and `test_y.npy` from the A3 files: I pool
the training data of all 100 clients (this task is not federated) and keep labels 0–9. I looked at 12 random images per
label (`results/figures/data_samples.png`) and, as far as I can tell, labels 0–9 are the digits 0–9. This gives
{{data|train_shape|0}} training and {{data|test_shape|0}} test images (28 × 28, float32, pixels in [0, 1],
background = 1.0). Classes are fairly balanced (largest/smallest = {{data|imbalance_max_over_min:.2f}}). Inside the
training pool there are {{data|train_dup_copies_removed}} exact duplicate copies (no label conflicts). I remove them
*before* the split, because a pair split across train and validation would make validation F1 partly measure
memorisation. {{data|test_exact_in_train}} test images are exact copies of training images. I did not change the
test set (that would be a choice made on test data), but I also report the test F1 without them. Then one fixed,
stratified 80/20 split gives {{data|n_train}} training and {{data|n_val}} validation images (no overlap).

**Model and training.** An MLP 784–128–10 with one hidden layer, whose activation is the tuned hyperparameter.
The input is inverted (1 − x) so the background is 0. The optimizer is mini-batch SGD with learning rate
{{protocol|lr}} and momentum {{protocol|momentum}}. These values are fixed for every configuration, and I picked
them in a small pilot on validation data only. Every epoch uses a fresh random permutation, and every update uses
*exactly* B samples (`drop_last`). The leftover `n mod B` samples change from epoch to epoch, so I expect that no sample is left out for long
(I check this in §5). If B were larger than a split (this only happens in my tiny tests), the batch is the whole split.

**The black box and "convergence".** With a fixed number of epochs, B = 16 makes 64 times more updates than
B = 1024, so small B could win only because it trained longer. So I train *every* configuration until the
validation loss has not improved (by more than $10^{-4}$) for {{protocol|patience}} epochs. The fitness is the
validation macro-F1 of the checkpoint with the lowest validation loss. The cap of {{protocol|max_epochs}} epochs
was never reached ({{n_hit_cap}} of all runs). Large B needs many more epochs: for ReLU the median best epoch is
{{epochs_to_best_median_by_act_B16_B1024|relu|0:.0f}} at B = 16 and
{{epochs_to_best_median_by_act_B16_B1024|relu|1:.0f}} at B = 1024, and for sigmoid it is
{{epochs_to_best_median_by_act_B16_B1024|sigmoid|0:.0f}} and {{epochs_to_best_median_by_act_B16_B1024|sigmoid|1:.0f}}.
Inside GA and BO the training seed is fixed (seed 0). So, as far as I can tell, $f(B,\text{act})$ is deterministic (on one GPU). A repeated
configuration costs nothing (cache), and a crashed search resumes by replaying its log. Macro-F1 is my own
GPU implementation; it matches `sklearn` to {{val|metric|max_abs_diff:.0e}} on 300 random cases, also when
classes are missing.

**The full landscape.** The space has only 3 × 1009 = 3027 configurations, so I trained *all* of them with
{{n_seeds}} seeds ({{n_table_runs}} runs, {{wall_total_hours:.1f}} GPU-hours on GTX 1080 and RTX A6000 cards). Figure 1 shows
the result. I use it as a kind of "ground truth" for testing the optimizers. Seed 0 is exactly the function the GA and the
BO see. The other seeds were never seen by them, so I use them to score a pick with less winner's-curse bias.
