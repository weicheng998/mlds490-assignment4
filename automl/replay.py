"""Replay the optimizers many times on the MEASURED landscape (no training; CPU).

The landscape table has the validation F1 of all 3027 configs for training seeds 0, 1, 2 (automl/sweep.py).
  * f0(B, act) = table value for seed 0 = exactly what the GA/BO black box returns (same seed, same protocol).
  * "independent" value of a pick = mean F1 over seeds 1 and 2. The optimizers never saw these seeds, so this
    score is not inflated by the selection ("winner's curse"); it is the fair way to ask whether a pick is good.
For each method I run 100 optimizer seeds and record (a) the pick, (b) best-so-far curves vs the number of
distinct configurations trained (the real cost), (c) the independent score and its percentile among all 3027.
References: random search with the same budget, and exhaustive search on seed 0 (argmax of f0 over all 3027).
-> results/validation/replay.json, results/landscape/landscape.npz
usage: python -m automl.replay [--runs 100]
"""
import argparse
import glob
import os
import warnings
from multiprocessing import Pool

import numpy as np

from automl.common import ACTS, B_MAX, B_MIN, RESULTS, read_jsonl, save_json
from automl.train import PROTOCOL, protocol_id

warnings.filterwarnings("ignore")
NB = B_MAX - B_MIN + 1


def load_table(pattern="table_*.jsonl", seeds=(0, 1, 2, 3, 4), field="f1"):
    pid = protocol_id(PROTOCOL)
    T = np.full((len(seeds), 3, NB), np.nan)
    extra = {}
    for p in glob.glob(os.path.join(RESULTS, "evals", pattern)):
        for r in read_jsonl(p):
            if r.get("pid") != pid or r["seed"] not in seeds:
                continue
            T[seeds.index(r["seed"]), ACTS.index(r["act"]), r["B"] - B_MIN] = r[field]
    return T


class Lookup:
    def __init__(self, F):
        self.F = F
        self.seen = []

    def __call__(self, B, act):
        self.seen.append((int(B), act))
        v = self.F[ACTS.index(act), B - B_MIN]
        if not np.isfinite(v):
            raise KeyError(f"missing table value {act} {B}")
        return float(v)


G = {}


def _init(F0, Find):
    G["F0"], G["Find"] = F0, Find


def _score(B, act):
    return float(G["Find"][ACTS.index(act), B - B_MIN])


def _curve(seen):
    """best-so-far (by f0, what the optimizer sees) -> independent score, indexed by # distinct configs trained."""
    best, out, uniq = None, [], set()
    for B, a in seen:
        if (B, a) in uniq:
            continue
        uniq.add((B, a))
        v = float(G["F0"][ACTS.index(a), B - B_MIN])
        if best is None or v > best[0]:
            best = (v, B, a)
        out.append((best[0], _score(best[1], best[2])))
    return out


def job(args):
    method, kw, seed = args
    f = Lookup(G["F0"])
    if method == "ga":
        from automl.ga import run_ga
        r = run_ga(f, seed=seed, **kw)
    elif method == "bo":
        from automl.bo import run_bo
        r = run_bo(f, seed=seed, **kw)
        r.pop("opt")
    else:  # random search
        rng = np.random.default_rng(seed + 777)
        best = None
        for _ in range(kw["n"]):
            B, a = int(rng.integers(B_MIN, B_MAX + 1)), ACTS[int(rng.integers(3))]
            y = f(B, a)
            if best is None or y > best[2]:
                best = (B, a, y)
        r = dict(best=dict(B=best[0], act=best[1], fitness=best[2]))
    b = r["best"]
    return dict(B=b["B"], act=b["act"], f0=b["fitness"], ind=_score(b["B"], b["act"]),
                n_unique=len(set(f.seen)), n_calls=len(f.seen), curve=_curve(f.seen))


METHODS = {
    "GA (default: age + 1 elite)": ("ga", dict(generations=30)),
    "GA pure age-based": ("ga", dict(generations=30, elitism=False)),
    "GA raw roulette": ("ga", dict(generations=30, scaling="raw")),
    "GA uniform parents": ("ga", dict(generations=30, scaling="uniform")),
    "GA no mutation": ("ga", dict(generations=30, pm=0.0)),
    "BO (mine: log2 B, ARD, UCB)": ("bo", dict(n_init=5, n_iter=35)),
    "BO EI": ("bo", dict(n_init=5, n_iter=35, acq="ei")),
    "BO package default": ("bo", dict(n_init=5, n_iter=35, space="int", kernel="default")),
    "random search (40)": ("rs", dict(n=40)),
    "random search (80)": ("rs", dict(n=80)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    T = load_table()
    n_missing = int(np.isnan(T).sum())
    print("missing table entries per seed:", np.isnan(T).sum(axis=(1, 2)).tolist())
    F0 = T[0]
    full = [k for k in range(1, T.shape[0]) if not np.isnan(T[k]).any()]  # only complete independent seeds
    Find = np.nanmean(T[full], axis=0)
    print("independent seeds used:", full)
    os.makedirs(os.path.join(RESULTS, "landscape"), exist_ok=True)
    np.savez_compressed(os.path.join(RESULTS, "landscape", "landscape.npz"), T=T,
                        best_epoch=load_table(field="best_epoch"), epochs=load_table(field="epochs"),
                        wall=load_table(field="wall"), hit_cap=load_table(field="hit_cap"))
    flat_ind = Find.ravel()
    order = np.sort(flat_ind[np.isfinite(flat_ind)])

    def pct(v):
        return float(np.searchsorted(order, v, side="right") / len(order))

    k0 = np.unravel_index(np.nanargmax(F0), F0.shape)
    exh = dict(B=int(k0[1] + B_MIN), act=ACTS[k0[0]], f0=float(F0[k0]), ind=float(Find[k0]))
    exh["ind_pct"] = pct(exh["ind"])
    kind = np.unravel_index(np.nanargmax(Find), Find.shape)
    res = dict(n_missing=n_missing, independent_seeds=full, exhaustive_seed0=exh,
               best_independent=dict(B=int(kind[1] + B_MIN), act=ACTS[kind[0]], ind=float(Find[kind])),
               median_independent=float(np.median(order)), methods={})
    with Pool(a.procs, initializer=_init, initargs=(F0, Find)) as pool:
        for name, (m, kw) in METHODS.items():
            rs = pool.map(job, [(m, kw, s) for s in range(a.runs)])
            ind = np.array([r["ind"] for r in rs])
            L = max(len(r["curve"]) for r in rs)
            cur = np.full((len(rs), L), np.nan)
            for i, r in enumerate(rs):
                c = [x[1] for x in r["curve"]]
                cur[i, :len(c)] = c
                cur[i, len(c):] = c[-1]
            picks = {}
            for r in rs:
                picks[f"{r['act']} {r['B']}"] = picks.get(f"{r['act']} {r['B']}", 0) + 1
            res["methods"][name] = dict(
                ind_mean=float(ind.mean()), ind_median=float(np.median(ind)), ind_q10=float(np.quantile(ind, .1)),
                ind_pct_median=float(np.median([pct(v) for v in ind])),
                f0_mean=float(np.mean([r["f0"] for r in rs])),
                frac_found_exhaustive_pick=float(np.mean([(r["B"], r["act"]) == (exh["B"], exh["act"]) for r in rs])),
                act_freq={x: float(np.mean([r["act"] == x for r in rs])) for x in ACTS},
                B_median=float(np.median([r["B"] for r in rs])),
                B_q10_q90=[float(np.quantile([r["B"] for r in rs], q)) for q in (.1, .9)],
                n_unique_mean=float(np.mean([r["n_unique"] for r in rs])),
                n_calls_mean=float(np.mean([r["n_calls"] for r in rs])),
                curve_median=np.nanmedian(cur, 0).round(5).tolist(), curve_q25=np.nanquantile(cur, .25, 0).round(5).tolist(),
                curve_q75=np.nanquantile(cur, .75, 0).round(5).tolist(), top_picks=sorted(picks.items(), key=lambda x: -x[1])[:6])
            r_ = res["methods"][name]
            print(f"{name:32s} ind {r_['ind_mean']:.4f} pct {r_['ind_pct_median']:.3f} uniq {r_['n_unique_mean']:.1f} "
                  f"acts {r_['act_freq']} B {r_['B_median']}", flush=True)
    # Mann-Whitney between GA / BO and random search at matched budgets
    save_json(os.path.join(RESULTS, "validation", "replay.json"), res)
    print("exhaustive seed-0 pick:", exh, "best independent:", res["best_independent"])


if __name__ == "__main__":
    main()
