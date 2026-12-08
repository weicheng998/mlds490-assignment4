"""Shared pieces: paths, CUDA enforcement, determinism, the MLP, macro-F1, append-only JSONL logs."""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
NUM_CLASSES = 10
IN_DIM = 28 * 28
HIDDEN = 128
ACTS = ("relu", "sigmoid", "tanh")
B_MIN, B_MAX = 16, 1024


# ---------------------------------------------------------------- device ----
def get_device(allow_cpu=False):
    """CUDA is required for training/evaluation. `allow_cpu` is only for smoke tests and cheap tests."""
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            raise RuntimeError(f"{torch.cuda.device_count()} GPUs visible. Set CUDA_VISIBLE_DEVICES to ONE card.")
        return torch.device("cuda:0")
    if allow_cpu:
        print("[warn] CUDA unavailable; running on CPU because --allow-cpu was given (smoke test only).", flush=True)
        return torch.device("cpu")
    raise RuntimeError("CUDA is not available. Training/evaluation requires a GPU "
                       "(use --allow-cpu only for local smoke tests).")


def device_name(dev):
    return torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"


def set_deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def sub_seed(*parts):
    """Deterministic 63-bit seed from a tuple of ints (independent streams)."""
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(2, dtype=np.uint64)[0] >> 1)


# ----------------------------------------------------------------- model ----
def make_act(name):
    return {"relu": nn.ReLU(), "sigmoid": nn.Sigmoid(), "tanh": nn.Tanh()}[name]


class MLP(nn.Module):
    """784 -> 128 -> 10 with one hidden layer; the hidden activation is the tuned hyperparameter.

    The input is the image as given (background 1.0, ink near 0). The first op inverts it (1 - x) so the
    background is 0; for an MLP this is an affine re-parametrisation of the first layer.
    """

    def __init__(self, act="relu", hidden=HIDDEN):
        super().__init__()
        self.fc1 = nn.Linear(IN_DIM, hidden)
        self.act = make_act(act)
        self.fc2 = nn.Linear(hidden, NUM_CLASSES)

    def forward(self, x):
        h = (1.0 - x).reshape(x.shape[0], IN_DIM)
        return self.fc2(self.act(self.fc1(h)))


# ---------------------------------------------------------------- metric ----
def confusion(y_true, y_pred, k=NUM_CLASSES):
    return torch.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def macro_f1(y_true, y_pred, k=NUM_CLASSES):
    """Macro-averaged F1 over the k classes. F1_c = 2TP / (2TP + FP + FN); a class that is absent from
    both y_true and y_pred gets F1 = 0 (same as sklearn's zero_division=0); a class that is never predicted
    gets F1 = 0. Checked against sklearn in tests (python -m automl.validate --tests metric)."""
    cm = confusion(y_true, y_pred, k).double()
    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = torch.where(den > 0, 2 * tp / den.clamp(min=1), torch.zeros_like(den))
    return float(f1.mean())


# ------------------------------------------------------------------- io ----
def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:  # a half-written last line after a crash
                    pass
    return out


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
