"""Run the GA or the BO on the REAL black box (training on the GPU), with logging and resume.

Black box: f(B, act) = validation macro-F1 at convergence (automl/train.py) with training seed 0, so f is a
deterministic function and every evaluation can be cached. Re-running a search with the same name replays its
cached evaluations, so a crashed run resumes where it stopped. Outputs in results/search/<name>/:
  history.jsonl (GA: one line per generation; BO: one line per probe), summary.json, progress.txt (BO table)
and every training run in results/evals/live_<name>.jsonl (config, seed, F1, epochs, wall time, curves).

usage: CUDA_VISIBLE_DEVICES=0 python -m automl.search --method ga --name ga_s0 --seed 0
       CUDA_VISIBLE_DEVICES=0 python -m automl.search --method bo --name bo_s0 --seed 0
"""
import argparse
import json
import os
import re
import time

from automl.common import RESULTS, append_jsonl, device_name, get_device, now, save_json, set_deterministic
from automl.train import PROTOCOL, Evaluator, load_data_on, protocol_id

GA_DEFAULT = dict(pop_size=12, lifespan=3, generations=30, pc=0.9, pm=1 / 11, scaling="window", eps=0.1, act_code="ternary", elitism=True)
BO_DEFAULT = dict(n_init=5, n_iter=35, space="log2", kernel="ard", alpha=0.05, acq="ucb", kappa=2.576)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["ga", "bo"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0, help="optimizer seed (the training seed of f stays 0)")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--opts", default="{}", help="JSON overrides of the GA/BO settings")
    ap.add_argument("--no-elite", action="store_true", help="GA: pure age-based replacement (ablation)")
    ap.add_argument("--cache", default=None, help="name of the evaluation log to share (default: --name)")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    set_deterministic()
    dev = get_device(a.allow_cpu)
    data, info = load_data_on(dev)
    out = os.path.join(RESULTS, "search", a.name)
    os.makedirs(out, exist_ok=True)
    ev = Evaluator(data, os.path.join(RESULTS, "evals", f"live_{a.cache or a.name}.jsonl"), dev_name=device_name(dev),
                   tag=a.name)
    f = lambda B, act: ev(B, act, a.train_seed)
    hist_path = os.path.join(out, "history.jsonl")
    if os.path.exists(hist_path):
        os.remove(hist_path)  # rebuilt from scratch on every (re)start; evaluations come from the cache
    t0 = time.time()
    settings = dict(GA_DEFAULT if a.method == "ga" else BO_DEFAULT, **json.loads(a.opts))
    if a.no_elite:
        settings["elitism"] = False

    def cb(rec):
        rec = dict(rec, n_calls=ev.n_calls, n_trained=len(ev.cache), elapsed=round(time.time() - t0, 1))
        append_jsonl(hist_path, rec)
        msg = (f"gen {rec['gen']:3d} mean {rec['mean']:.4f} max {rec['max']:.4f} uniq {rec['n_unique_pheno']}"
               if a.method == "ga" else f"probe {rec['i']:3d} {rec['act']:7s} B={rec['B']:4d} f1={rec['target']:.4f}")
        print(f"[{now()}] {msg} trained={len(ev.cache)}", flush=True)

    if a.method == "ga":
        from automl.ga import run_ga
        r = run_ga(f, seed=a.seed, callback=cb, **settings)
        summ = dict(best=r["best"], n_repaired=r["n_repaired"], n_individuals=r["n_individuals"])
    else:
        from automl.bo import run_bo
        r = run_bo(f, seed=a.seed, capture=True, callback=cb, **settings)
        prog = re.sub(r"\x1b\[[0-9;]*m", "", r["progress"])
        open(os.path.join(out, "progress.txt"), "w").write(prog)
        print(prog, flush=True)
        summ = dict(best=r["best"], length_scale=r["length_scale"])
    best_rec = ev.record(summ["best"]["B"], summ["best"]["act"], a.train_seed)
    summ.update(method=a.method, name=a.name, seed=a.seed, train_seed=a.train_seed, settings=settings,
                protocol=PROTOCOL, pid=protocol_id(PROTOCOL), data=info, gpu=device_name(dev),
                n_evaluations=ev.n_calls, n_unique_trained=len(ev.cache),
                best_epoch=best_rec["best_epoch"], best_steps=best_rec["best_steps"],
                wall_total=round(time.time() - t0, 1),
                train_wall_sum=round(sum(r_["wall"] for r_ in ev.cache.values()), 1))
    save_json(os.path.join(out, "summary.json"), summ)
    print("BEST", summ["best"], flush=True)


if __name__ == "__main__":
    main()
