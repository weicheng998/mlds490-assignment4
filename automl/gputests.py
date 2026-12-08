"""Validation experiments on the real task that need training (GPU). Each writes results/validation/<test>.json.

  patience   Is "convergence" really converged? 75 configs (25 log-spaced B x 3 acts), seed 0, trained with
             patience 50 (instead of 10). From the same run's curve I replay the stopping rule with patience
             5/10/20/30/50. Prediction: F1(p=10) vs F1(p=50) differ much less than the seed noise, and the
             ranking of configs (Spearman) stays ~ the same.
  shuffled   Control: training labels randomly permuted (validation labels untouched). Then no config can beat
             chance, so a correct pipeline gives F1 ~ 0.1 or less for every B/act and BO's "best" is no better
             than chance. If F1 were high, something would leak validation information.
  lrscale    Why does small B win? My hypothesis: SGD noise ~ lr / B acts as a regulariser. If lr is scaled
             linearly with B (lr = 0.05 * B / 64), lr / B is the same for every B, so the advantage of small B
             should mostly disappear (flatter F1-vs-B curve). 8 B values x 3 acts x 2 seeds.

usage: CUDA_VISIBLE_DEVICES=0 python -m automl.gputests --tests patience,shuffled,lrscale
"""
import argparse
import os

import numpy as np
import torch
from scipy import stats

from automl.common import ACTS, RESULTS, append_jsonl, device_name, get_device, read_jsonl, save_json, set_deterministic
from automl.sweep import coarse_Bs
from automl.train import PROTOCOL, load_data_on, train_run

OUT = os.path.join(RESULTS, "validation")


def replay_patience(curve, P, min_delta=PROTOCOL["min_delta"]):
    best, bf, be, bad = float("inf"), None, 0, 0
    for e, (vl, vf) in enumerate(zip(curve["val_loss"], curve["val_f1"]), 1):
        if vl < best - min_delta:
            best, bf, be, bad = vl, vf, e, 0
        else:
            bad += 1
            if bad >= P:
                return bf, be, e
    return bf, be, len(curve["val_loss"])


def t_patience(data, dev):
    log_p = os.path.join(RESULTS, "evals", "patience50.jsonl")
    done = {(r["act"], r["B"]) for r in read_jsonl(log_p)}
    p = dict(PROTOCOL, patience=50)
    for B in coarse_Bs():
        for a in ACTS:
            if (a, B) in done:
                continue
            r = train_run(*data, B, a, 0, p)
            r.update(gpu=device_name(dev))
            append_jsonl(log_p, r)
            print(a, B, r["f1"], r["epochs"], flush=True)
    recs = read_jsonl(log_p)
    rows = []
    for r in recs:
        row = dict(B=r["B"], act=r["act"], hit_cap=r["hit_cap"])
        for P in (5, 10, 20, 30, 50):
            f, be, stop = replay_patience(r["curve"], P)
            row[f"f1_p{P}"], row[f"stop_p{P}"] = f, stop
        rows.append(row)
    d10 = np.array([r["f1_p50"] - r["f1_p10"] for r in rows])
    rho = stats.spearmanr([r["f1_p10"] for r in rows], [r["f1_p50"] for r in rows]).statistic
    save_json(os.path.join(OUT, "patience.json"), dict(
        prediction="F1 with patience 10 vs 50 differs much less than the seed-to-seed SD (~0.003); ranking kept",
        n=len(rows), mean_gain_p50_minus_p10=float(d10.mean()), max_gain=float(d10.max()),
        frac_changed=float(np.mean(np.abs(d10) > 0)), spearman_p10_p50=float(rho),
        mean_epochs_p10=float(np.mean([r["stop_p10"] for r in rows])),
        mean_epochs_p50=float(np.mean([r["stop_p50"] for r in rows])), n_hit_cap=int(sum(r["hit_cap"] for r in rows)),
        rows=rows))


def t_shuffled(data, dev):
    Xtr, ytr, Xva, yva = data
    g = torch.Generator(device="cpu").manual_seed(123)
    ysh = ytr[torch.randperm(len(ytr), generator=g).to(dev)]
    log_p = os.path.join(RESULTS, "evals", "shuffled.jsonl")
    done = {(r["act"], r["B"]): r for r in read_jsonl(log_p)}

    def f(B, a):
        if (a, B) not in done:
            r = train_run(Xtr, ysh, Xva, yva, B, a, 0)
            r.update(gpu=device_name(dev))
            append_jsonl(log_p, r)
            done[(a, B)] = r
        return done[(a, B)]["f1"]
    from automl.bo import run_bo
    r = run_bo(f, seed=0, n_init=5, n_iter=15)
    vals = [x["f1"] for x in done.values()]
    save_json(os.path.join(OUT, "shuffled.json"), dict(
        prediction="with shuffled training labels every config gives val macro-F1 near chance (<= ~0.1); BO's best is "
                   "not meaningfully above chance; real-label F1 is ~0.95",
        n_evals=len(vals), f1_min=float(min(vals)), f1_max=float(max(vals)), f1_mean=float(np.mean(vals)),
        bo_best=r["best"], epochs=[x["epochs"] for x in done.values()]))


def t_lrscale(data, dev):
    log_p = os.path.join(RESULTS, "evals", "lrscale.jsonl")
    done = {(r["act"], r["B"], r["seed"]) for r in read_jsonl(log_p)}
    Bs = [16, 32, 64, 128, 256, 512, 768, 1024]
    for s in (0, 1):
        for B in Bs:
            for a in ACTS:
                if (a, B, s) in done:
                    continue
                p = dict(PROTOCOL, lr=0.05 * B / 64)
                r = train_run(*data, B, a, s, p)
                r.update(gpu=device_name(dev), lr=p["lr"])
                append_jsonl(log_p, r)
                print(a, B, s, round(r["f1"], 4), r["epochs"], r["diverged"], flush=True)
    recs = read_jsonl(log_p)
    rows = {}
    for a in ACTS:
        rows[a] = {B: float(np.mean([r["f1"] for r in recs if r["act"] == a and r["B"] == B])) for B in Bs}
    save_json(os.path.join(OUT, "lrscale.json"), dict(
        prediction="with lr proportional to B (constant lr/B) the F1-vs-B curve is much flatter than with fixed lr",
        lr_rule="lr = 0.05 * B / 64", f1_by_act_B=rows,
        n_diverged=int(sum(r["diverged"] for r in recs))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default="patience,shuffled,lrscale")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    set_deterministic()
    dev = get_device(a.allow_cpu)
    data, _ = load_data_on(dev)
    for t in a.tests.split(","):
        {"patience": t_patience, "shuffled": t_shuffled, "lrscale": t_lrscale}[t](data, dev)
        print("done", t, flush=True)
