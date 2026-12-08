"""The black box: train the MLP with (B, activation) by mini-batch SGD until convergence; return validation F1.

Convergence (same rule for every B, so small B does not win only because it got more updates):
  * after every epoch compute the validation loss and validation macro-F1;
  * stop when the validation loss has not improved by more than `min_delta` for `patience` epochs
    (or at `max_epochs`, which is then flagged as `hit_cap`);
  * the black-box value is the validation F1 of the model at the epoch with the lowest validation loss
    (the early-stopping checkpoint). Max-over-epochs F1 and last-epoch F1 are also logged.
Every epoch uses a fresh random permutation; batches have exactly B samples (drop_last), so B is the real
batch size of every update. If B > n (only possible on tiny test splits) the batch is the whole split.
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from automl.common import (ACTS, B_MAX, B_MIN, MLP, RESULTS, append_jsonl, device_name, get_device,
                           macro_f1, now, read_jsonl, set_deterministic, sub_seed)

# Training protocol used everywhere (chosen by the pilot in PLAN.md, on validation data only).
PROTOCOL = dict(lr=0.05, momentum=0.9, patience=10, min_delta=1e-4, max_epochs=3000, hidden=128, dedupe=True)


def protocol_id(p):
    return hashlib.md5(json.dumps(p, sort_keys=True).encode()).hexdigest()[:8]


@torch.no_grad()
def evaluate(model, X, y, bs=4096):
    model.eval()
    loss, preds = 0.0, []
    for i in range(0, len(y), bs):
        out = model(X[i:i + bs])
        loss += float(F.cross_entropy(out, y[i:i + bs], reduction="sum"))
        preds.append(out.argmax(1))
    model.train()
    p = torch.cat(preds)
    return loss / len(y), macro_f1(y, p), float((p == y).float().mean())


def train_run(Xtr, ytr, Xva, yva, B, act, seed, proto=PROTOCOL, fixed_steps=None, track_train=False,
              keep_model=False, on_batch=None):
    """Train one model. With `fixed_steps` (final retraining) there is no validation set and no early stopping."""
    dev = Xtr.device
    n = len(ytr)
    B_eff = int(min(B, n))
    spe = n // B_eff  # steps per epoch (drop_last)
    torch.manual_seed(sub_seed(seed, 1))
    model = MLP(act, proto["hidden"]).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=proto["lr"], momentum=proto["momentum"])
    g = torch.Generator(device=dev)
    g.manual_seed(sub_seed(seed, 2))
    curve = {"val_f1": [], "val_loss": [], "train_loss": [], "train_f1": [], "samples": []}
    best = dict(loss=float("inf"), f1=None, epoch=0, acc=None)
    best_state = None
    bad, steps, seen, diverged = 0, 0, 0, False
    max_epochs = proto["max_epochs"] if fixed_steps is None else int(np.ceil(fixed_steps / spe))
    t0 = time.time()
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        perm = torch.randperm(n, device=dev, generator=g)
        tl = torch.zeros((), device=dev)
        n_this = spe if fixed_steps is None else min(spe, fixed_steps - steps)
        for i in range(n_this):
            idx = perm[i * B_eff:(i + 1) * B_eff]
            if on_batch is not None:
                on_batch(epoch, idx)
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.detach()
        steps += n_this
        seen += n_this * B_eff
        tl = float(tl) / max(n_this, 1)
        curve["train_loss"].append(round(tl, 5))
        curve["samples"].append(seen)
        if track_train:
            curve["train_f1"].append(round(evaluate(model, Xtr, ytr)[1], 5))
        if not np.isfinite(tl):
            diverged = True
            break
        if Xva is None:
            continue
        vl, vf, va = evaluate(model, Xva, yva)
        curve["val_loss"].append(round(vl, 5))
        curve["val_f1"].append(round(vf, 5))
        if vl < best["loss"] - proto["min_delta"]:
            best = dict(loss=vl, f1=vf, epoch=epoch, acc=va)
            bad = 0
            if keep_model:
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= proto["patience"]:
                break
    if Xva is not None and best["f1"] is None:  # diverged in the first epoch
        _, vf, va = evaluate(model, Xva, yva)
        best = dict(loss=float("nan"), f1=vf, epoch=epoch, acc=va)
    out = dict(B=int(B), B_eff=B_eff, act=act, seed=int(seed), steps_per_epoch=spe, epochs=epoch, steps=steps,
               diverged=diverged, wall=round(time.time() - t0, 3), curve=curve)
    if Xva is not None:
        out.update(f1=best["f1"], best_epoch=best["epoch"], best_val_loss=best["loss"], val_acc=best["acc"],
                   best_steps=best["epoch"] * spe, f1_max=max(curve["val_f1"]) if curve["val_f1"] else None,
                   f1_last=curve["val_f1"][-1] if curve["val_f1"] else None,
                   hit_cap=(epoch == proto["max_epochs"] and bad < proto["patience"] and not diverged))
    if keep_model:
        if best_state is not None:
            model.load_state_dict(best_state)
        out["model"] = model
    return out


class Evaluator:
    """f(B, act, seed) -> validation F1, with an append-only JSONL log that doubles as a cache.

    Key = (protocol id, act, B, seed). Every call is logged (config, seed, F1, epochs, wall time, curves),
    so experiments can be audited and plots rebuilt without retraining; a restarted search replays its own
    earlier evaluations from the log (cache hits), which is how GA/BO runs resume after a crash.
    """

    def __init__(self, data, log_path, proto=PROTOCOL, read_paths=(), dev_name="", tag=""):
        self.Xtr, self.ytr, self.Xva, self.yva = data
        self.log_path, self.proto, self.pid, self.tag = log_path, proto, protocol_id(proto), tag
        self.dev_name = dev_name
        self.cache = {}
        for p in list(read_paths) + [log_path]:
            for r in read_jsonl(p):
                if r.get("pid") == self.pid:
                    self.cache[(r["act"], r["B"], r["seed"])] = r
        self.n_calls = self.n_hits = 0

    def __call__(self, B, act, seed=0):
        B, seed = int(B), int(seed)
        assert act in ACTS and B_MIN <= B <= B_MAX, (B, act)
        self.n_calls += 1
        key = (act, B, seed)
        if key in self.cache:
            self.n_hits += 1
            return self.cache[key]["f1"]
        r = train_run(self.Xtr, self.ytr, self.Xva, self.yva, B, act, seed, self.proto)
        r.update(pid=self.pid, tag=self.tag, gpu=self.dev_name, time=now())
        append_jsonl(self.log_path, r)
        self.cache[key] = r
        return r["f1"]

    def record(self, B, act, seed=0):
        return self.cache[(act, int(B), int(seed))]


def load_data_on(dev):
    from automl.data import load_trainval, to_dev
    X, y, tr, va, info = load_trainval()
    Xtr, ytr = to_dev(X[tr], y[tr], dev)
    Xva, yva = to_dev(X[va], y[va], dev)
    return (Xtr, ytr, Xva, yva), info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="one black-box evaluation (debug / timing)")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--act", default="relu", choices=ACTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--momentum", type=float, default=None)
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    set_deterministic()
    dev = get_device(a.allow_cpu)
    data, info = load_data_on(dev)
    p = dict(PROTOCOL)
    if a.lr is not None:
        p["lr"] = a.lr
    if a.momentum is not None:
        p["momentum"] = a.momentum
    r = train_run(*data, a.B, a.act, a.seed, p)
    print(info, device_name(dev))
    print({k: v for k, v in r.items() if k != "curve"})
