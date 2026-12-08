"""Data loading. Only `load_test` reads the test files, and only automl/final.py calls it."""
import os

import numpy as np
import torch

from automl.common import DATA_DIR

SPLIT_SEED = 0  # the 80/20 split is fixed for the whole project (seeds below change init + batch order only)


def dedupe(X, y):
    """Remove exact duplicate images within the training pool (keep the first copy).

    If two copies of one image were split into train and validation, validation would partly measure
    memorisation. Returns kept indices and the number of removed copies (and how many had a different label).
    """
    flat = X.reshape(len(X), -1)
    _, first, inv = np.unique(flat, axis=0, return_index=True, return_inverse=True)
    keep = np.sort(first)
    inv = inv.reshape(-1)
    conflict = int(sum(len(set(y[inv == g])) > 1 for g in np.unique(inv[np.bincount(inv)[inv] > 1])))
    return keep, len(X) - len(keep), conflict


def stratified_split(y, frac_val=0.2, seed=SPLIT_SEED):
    """80/20 split, stratified by class, fixed seed. Returns (train_idx, val_idx) as sorted arrays."""
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        nv = int(round(frac_val * len(idx)))
        va.append(idx[:nv])
        tr.append(idx[nv:])
    return np.sort(np.concatenate(tr)), np.sort(np.concatenate(va))


def load_trainval(data_dir=DATA_DIR, do_dedupe=True):
    X = np.load(os.path.join(data_dir, "train_X.npy")).astype(np.float32)
    y = np.load(os.path.join(data_dir, "train_y.npy")).astype(np.int64)
    info = {"n_raw": int(len(y))}
    if do_dedupe:
        keep, n_rm, n_conf = dedupe(X, y)
        X, y = X[keep], y[keep]
        info.update(n_dup_removed=n_rm, n_dup_label_conflict=n_conf)
    tr, va = stratified_split(y)
    info.update(n_train=int(len(tr)), n_val=int(len(va)))
    return X, y, tr, va, info


def load_test(data_dir=DATA_DIR):
    X = np.load(os.path.join(data_dir, "test_X.npy")).astype(np.float32)
    y = np.load(os.path.join(data_dir, "test_y.npy")).astype(np.int64)
    return X, y


def to_dev(X, y, dev):
    return torch.as_tensor(X, device=dev), torch.as_tensor(y, device=dev)
