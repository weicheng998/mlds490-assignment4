"""Final models and the rule for how long to train them.

Problem: the final model is trained on train + validation (9,497 images), so there is no validation set left
for early stopping, and the test set must not be used to pick the length. Rule (decided before looking at the
test set, with the `rule` check below, which uses only train/validation data), `--rule`:
    steps:  the same number of SGD updates as the early-stopping checkpoint of the chosen config on the 80/20 split
    epochs: the same number of epochs (median best epoch x batches per epoch of train+val = more updates)
            -> the default and the rule used for the reported models (the `rule` check favoured it)
    (medians over the logged training seeds of that config).
`rule` mode checks this on a nested split: inside the 80% train part, a 80/20 "inner" split gives an
early-stopping length; then a model is trained on the whole 80% part for (a) the same number of updates or
(b) the same number of epochs, and scored on the real validation set. Prediction: both within seed noise of
an early-stopped model.

usage: CUDA_VISIBLE_DEVICES=0 python -m automl.final --mode rule  --B 16 --act relu --seeds 0,1,2,3,4
       CUDA_VISIBLE_DEVICES=0 python -m automl.final --mode final --B 17 --act relu --seeds 0,1,2,3,4 --rule epochs --name ga
Only `final` mode loads the test set, after training is finished.
"""
import argparse
import glob
import os

import numpy as np
import torch

from automl.common import RESULTS, device_name, get_device, macro_f1, read_jsonl, save_json, set_deterministic
from automl.data import load_test, load_trainval, stratified_split, to_dev
from automl.train import PROTOCOL, evaluate, protocol_id, train_run


def logged_best(B, act, seeds=(0, 1, 2)):
    pid = protocol_id(PROTOCOL)
    recs = {}
    for p in glob.glob(os.path.join(RESULTS, "evals", "*.jsonl")):
        for r in read_jsonl(p):
            if r.get("pid") == pid and r["B"] == B and r["act"] == act and r["seed"] in seeds:
                recs.setdefault(r["seed"], r)
    steps = [r["best_steps"] for r in recs.values()]
    epochs = [r["best_epoch"] for r in recs.values()]
    return int(np.median(steps)), float(np.median(epochs)), sorted(recs), steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rule", "final"], required=True)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--act", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--name", default=None)
    ap.add_argument("--rule", choices=["steps", "epochs"], default="epochs",
                    help="final length: same # SGD steps or same # epochs as the early-stopping checkpoint")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    set_deterministic()
    dev = get_device(a.allow_cpu)
    seeds = [int(s) for s in a.seeds.split(",")]
    X, y, tr, va, info = load_trainval()
    out = dict(B=a.B, act=a.act, seeds=seeds, protocol=PROTOCOL, gpu=device_name(dev), data=info)
    if a.mode == "rule":
        Xtr, ytr = to_dev(X[tr], y[tr], dev)
        Xva, yva = to_dev(X[va], y[va], dev)
        itr_, iva_ = stratified_split(y[tr], seed=1)  # inner split of the 80% part (different split seed)
        Xi, yi = Xtr[torch.as_tensor(itr_, device=dev)], ytr[torch.as_tensor(itr_, device=dev)]
        Xiv, yiv = Xtr[torch.as_tensor(iva_, device=dev)], ytr[torch.as_tensor(iva_, device=dev)]
        rows = []
        for s in seeds:
            inner = train_run(Xi, yi, Xiv, yiv, a.B, a.act, s)
            S = inner["best_steps"]
            spe_inner, spe_full = len(yi) // min(a.B, len(yi)), len(ytr) // min(a.B, len(ytr))
            same_steps = train_run(Xtr, ytr, None, None, a.B, a.act, s, fixed_steps=S, keep_model=True)
            S_ep = int(round(S / spe_inner * spe_full))  # same number of epochs on the bigger set
            same_ep = train_run(Xtr, ytr, None, None, a.B, a.act, s, fixed_steps=S_ep, keep_model=True)
            es = train_run(Xtr, ytr, Xva, yva, a.B, a.act, s)  # early stopping on the real val set (reference)
            rows.append(dict(seed=s, inner_best_steps=S, inner_f1=inner["f1"],
                             val_f1_same_steps=evaluate(same_steps["model"], Xva, yva)[1],
                             val_f1_same_epochs=evaluate(same_ep["model"], Xva, yva)[1], steps_same_epochs=S_ep,
                             val_f1_early_stopping=es["f1"], es_best_steps=es["best_steps"]))
            print(rows[-1], flush=True)
        out["rows"] = rows
        for k in ("val_f1_same_steps", "val_f1_same_epochs", "val_f1_early_stopping"):
            v = [r[k] for r in rows]
            out[k + "_mean"], out[k + "_sd"] = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        save_json(os.path.join(RESULTS, "final", f"rule_{a.act}_{a.B}.json"), out)
        return
    # ---------------- final: train on train + val, then (only then) evaluate on test
    S_steps, E_med, from_seeds, steps_list = logged_best(a.B, a.act)
    if len(from_seeds) < 3:
        raise SystemExit(f"need the logged seeds 0,1,2 of {a.act} B={a.B}, have {from_seeds}")
    spe_all = len(y) // min(a.B, len(y))
    S = S_steps if a.rule == "steps" else int(round(E_med * spe_all))
    Xall, yall = to_dev(X, y, dev)
    Xte_np, yte_np = load_test()
    Xte, yte = to_dev(Xte_np, yte_np, dev)
    # the 5 test images that also appear in the training pool (see datastats); reported separately, not used
    trh = {x.tobytes() for x in X}
    keep = torch.as_tensor([x.tobytes() not in trh for x in Xte_np], device=dev)
    rows = []
    for s in seeds:
        r = train_run(Xall, yall, None, None, a.B, a.act, s, fixed_steps=S, track_train=True, keep_model=True)
        m = r.pop("model")
        tl, tf, tacc = evaluate(m, Xte, yte)
        m.eval()
        with torch.no_grad():
            pred = m(Xte).argmax(1)
        f_no = macro_f1(yte[keep], pred[keep])
        rows.append(dict(seed=s, test_f1=tf, test_acc=tacc, test_loss=tl, test_f1_without_overlap=f_no,
                         epochs=r["epochs"], steps=r["steps"], train_f1_curve=r["curve"]["train_f1"],
                         train_loss_curve=r["curve"]["train_loss"], wall=r["wall"]))
        print({k: v for k, v in rows[-1].items() if "curve" not in k}, flush=True)
    tf = [r["test_f1"] for r in rows]
    out.update(rule=a.rule, steps=S, median_best_steps=S_steps, median_best_epoch=E_med, steps_from_seeds=from_seeds, steps_list=steps_list, n_trainval=int(len(y)),
               n_test=int(len(yte_np)), n_test_overlap=int((~keep).sum()), rows=rows,
               test_f1_mean=float(np.mean(tf)), test_f1_sd=float(np.std(tf, ddof=1)) if len(tf) > 1 else 0.0,
               test_f1_seed0=rows[0]["test_f1"] if seeds[0] == 0 else None)
    save_json(os.path.join(RESULTS, "final", f"final_{a.name or a.act + '_' + str(a.B)}.json"), out)


if __name__ == "__main__":
    main()
