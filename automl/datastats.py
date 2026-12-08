"""Data inspection (no GPU, no training): shapes, dtype, pixel range, class balance, duplicates within train,
exact train/test overlap, a figure with sample images per label (to check that labels 0-9 really are digits).
-> results/data/stats.json, results/figures/data_samples.png
Reading the test labels here is only descriptive; nothing computed here is used for any choice.
"""
import os

import numpy as np

from automl.common import RESULTS, save_json
from automl.data import DATA_DIR, dedupe, stratified_split


def row_hashes(X):
    return np.array([hash(x.tobytes()) for x in X.reshape(len(X), -1)])


def main():
    X = np.load(os.path.join(DATA_DIR, "train_X.npy"))
    y = np.load(os.path.join(DATA_DIR, "train_y.npy"))
    Xt = np.load(os.path.join(DATA_DIR, "test_X.npy"))
    yt = np.load(os.path.join(DATA_DIR, "test_y.npy"))
    cid = np.load(os.path.join(DATA_DIR, "train_client.npy"))
    s = dict(train_shape=list(X.shape), test_shape=list(Xt.shape), dtype=str(X.dtype),
             pixel_min=float(X.min()), pixel_max=float(X.max()),
             background_frac_eq1=float((X == 1.0).mean()), median_pixel=float(np.median(X)),
             train_counts=np.bincount(y, minlength=10).tolist(), test_counts=np.bincount(yt, minlength=10).tolist(),
             n_clients_with_digits=int(len(np.unique(cid))))
    keep, n_rm, n_conf = dedupe(X, y)
    s.update(train_dup_copies_removed=int(n_rm), train_dup_label_conflicts=int(n_conf))
    ht, hte = row_hashes(X), row_hashes(Xt)
    # confirm candidate matches byte by byte (hash collisions)
    train_map = {}
    for i, h in enumerate(ht):
        train_map.setdefault(h, []).append(i)
    overlap = [(j, train_map[h]) for j, h in enumerate(hte) if h in train_map]
    overlap = [(j, [i for i in ii if np.array_equal(X[i], Xt[j])]) for j, ii in overlap]
    overlap = [(j, ii) for j, ii in overlap if ii]
    s.update(test_exact_in_train=len(overlap),
             test_exact_in_train_same_label=int(sum(all(y[i] == yt[j] for i in ii) for j, ii in overlap)),
             test_dups_within_test=int(len(Xt) - len(np.unique(Xt.reshape(len(Xt), -1), axis=0))))
    Xd, yd = X[keep], y[keep]
    tr, va = stratified_split(yd)
    s.update(n_after_dedupe=int(len(yd)), n_train=int(len(tr)), n_val=int(len(va)),
             train_split_counts=np.bincount(yd[tr], minlength=10).tolist(),
             val_split_counts=np.bincount(yd[va], minlength=10).tolist(),
             trainval_overlap_after_dedupe=int(len(set(row_hashes(Xd[tr])) & set(row_hashes(Xd[va])))),
             imbalance_max_over_min=float(np.bincount(y).max() / np.bincount(y).min()))
    save_json(os.path.join(RESULTS, "data", "stats.json"), s)
    for k, v in s.items():
        print(f"{k}: {v}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(10, 12, figsize=(6, 5))
    for c in range(10):
        idx = rng.choice(np.flatnonzero(y == c), 12, replace=False)
        for k, i in enumerate(idx):
            ax[c, k].imshow(X[i], cmap="gray", vmin=0, vmax=1)
            ax[c, k].axis("off")
        ax[c, 0].set_title(str(c), x=-0.35, y=0.15, fontsize=8)
    fig.suptitle("12 random training images per label 0-9 (rows)", fontsize=9)
    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
    fig.savefig(os.path.join(RESULTS, "figures", "data_samples.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
