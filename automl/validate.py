"""Validation experiments that do not need the GPU landscape (synthetic functions with a known optimum,
operator statistics, GP checks, batching, metric). Each test states a prediction, measures, and writes
results/validation/<test>.json. Run all:  python -m automl.validate --tests all   (CPU is fine: no real model
is trained except the tiny `batching` test, which runs with --allow-cpu).

Synthetic "F1-like" function used by several tests (values in the same narrow range as the real F1):
    f(B, act) = top + off[act] - c * (log2 B - log2 B*)^2  (+ frozen Gaussian noise, sd `noise`)
Frozen noise = a fixed random value per (B, act), like the real black box with a fixed training seed.
"""
import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy import stats

from automl.common import ACTS, B_MAX, B_MIN, RESULTS, save_json, sub_seed

warnings.filterwarnings("ignore")
OUT = os.path.join(RESULTS, "validation")
ALL_B = np.arange(B_MIN, B_MAX + 1)


class Synth:
    def __init__(self, Bstar=200, off=None, top=0.965, c=0.002, noise=0.0, seed=0, kind="bowl"):
        self.Bstar, self.top, self.c, self.noise, self.seed, self.kind = Bstar, top, c, noise, seed, kind
        self.off = off if off is not None else {"relu": 0.0, "tanh": -0.003, "sigmoid": -0.010}
        tab = np.array([[self.true(B, a) for B in ALL_B] for a in ACTS])
        self.f_best = float(tab.max())
        k = np.unravel_index(tab.argmax(), tab.shape)
        self.arg_best = (int(ALL_B[k[1]]), ACTS[k[0]])
        self.n_calls = 0
        self.seen = set()

    def true(self, B, act):
        if self.kind == "act_only":
            return self.top + self.off[act]
        if self.kind == "const":
            return self.top
        return self.top + self.off[act] - self.c * (np.log2(B) - np.log2(self.Bstar)) ** 2

    def __call__(self, B, act):
        self.n_calls += 1
        self.seen.add((int(B), act))
        v = self.true(B, act)
        if self.noise:
            v += self.noise * np.random.default_rng(sub_seed(self.seed, B, ACTS.index(act))).standard_normal()
        return float(v)

    def regret(self, B, act):
        return self.f_best - self.true(B, act)


def random_search(f, n, seed):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n):
        B = int(rng.integers(B_MIN, B_MAX + 1))
        a = ACTS[int(rng.integers(3))]
        y = f(B, a)
        if best is None or y > best[2]:
            best = (B, a, y)
    return dict(B=best[0], act=best[1], fitness=best[2])


def log(name, d):
    save_json(os.path.join(OUT, f"{name}.json"), d)
    print(f"--- {name}")
    for k, v in d.items():
        if k not in ("details",):
            s = str(v)
            print(f"  {k}: {s[:300]}")


# ===================================================================== GA ====
def t_roulette():
    from automl.ga import roulette, roulette_weights
    rng = np.random.default_rng(0)
    n = 200_000
    f = np.array([0.0, 0.0, 0.2, 0.5, 0.3])
    p = roulette_weights(f, "raw")
    cnt = np.bincount(roulette(p, rng, n), minlength=len(f))
    nz = p > 0
    chi = stats.chisquare(cnt[nz], p[nz] * n)
    zero = np.zeros(6)
    cz = np.bincount(roulette(roulette_weights(zero, "raw"), rng, 60_000), minlength=6)
    one = np.array([0, 0, 0.9, 0, 0])
    c1 = np.bincount(roulette(roulette_weights(one, "raw"), rng, 10_000), minlength=5)
    near = np.linspace(0.950, 0.968, 12)  # 12 F1 values like a real population
    pr, pw = roulette_weights(near, "raw"), roulette_weights(near, "window")
    nanf = np.array([0.9, np.nan, 0.95])
    pn = roulette_weights(nanf, "window")
    log("ga_roulette", dict(
        prediction="selection frequency = w_i/sum(w) (chi-square p > 0.01); zero-fitness never picked; all-zero -> "
                   "uniform; raw F1 values in [0.950, 0.968] give almost no selection pressure (best/worst ~ 1.02)",
        freq=(cnt / n).round(4).tolist(), p=p.round(4).tolist(), chi2_p=float(chi.pvalue),
        zero_fitness_picks=int(cnt[~nz].sum()),
        all_zero_counts=cz.tolist(), all_zero_chi2_p=float(stats.chisquare(cz).pvalue),
        single_nonzero_counts=c1.tolist(),
        near_equal_raw_best_over_worst=float(pr[-1] / pr[0]), near_equal_window_best_over_worst=float(pw[-1] / pw[0]),
        near_equal_raw_p_best=float(pr[-1]), near_equal_window_p_best=float(pw[-1]),
        expected_parent_slots_of_best_per_gen_raw=float(8 * pr[-1]),
        expected_parent_slots_of_best_per_gen_window=float(8 * pw[-1]),
        nan_fitness_weights=pn.round(4).tolist()))


def t_encoding():
    from automl.ga import (B_to_v, L_BITS, N_ACT_BITS, bits_to_int, decode, encode, gray_decode, gray_encode,
                           int_to_bits, repair, v_to_B)
    rng = np.random.default_rng(0)
    Bs = [v_to_B(v) for v in range(1024)]
    reach = sorted(set(Bs))
    gaps = np.diff(reach)
    rel = gaps / np.array(reach[:-1])
    adj = all(bin(gray_encode(v) ^ gray_encode(v + 1)).count("1") == 1 for v in range(1023))
    rt = all(gray_decode(gray_encode(v)) == v for v in range(1024))
    n_invalid = 0
    for k in range(2 ** L_BITS):
        bits = int_to_bits(k, L_BITS)
        if bits_to_int(bits[:N_ACT_BITS]) >= 3:
            n_invalid += 1
    # activation marginal for random chromosomes after repair
    acts = []
    for _ in range(60_000):
        b, _ = repair(rng.integers(0, 2, L_BITS).tolist(), rng, "bits2")
        acts.append(decode(b, "bits2")[1])
    ac = np.array([acts.count(a) for a in ACTS])
    # round trip of every reachable B, both chromosome codes
    rtB = all(decode(encode(B, a, c), c) == (B, a) for B in reach for a in ACTS for c in ("ternary", "bits2"))
    # nearest reachable B for unreachable ones: max error
    err = max(abs(v_to_B(B_to_v(B)) - B) / B for B in range(B_MIN, B_MAX + 1))
    log("ga_encoding", dict(
        prediction="every 10-bit B pattern decodes to an integer B in [16, 1024] with both ends reachable; (bits2 code) "
                   "the invalid act code 11 (1/4 of 2-bit patterns) is repaired to a uniform valid code -> each act "
                   "~1/3 for random chromosomes; Gray neighbours differ in 1 bit; reachable B values are log-spaced "
                   "(gap 1 at small B, <= 5 near 1024) and any B is within 0.4% of a reachable one",
        n_patterns=2 ** L_BITS, n_invalid_act_patterns=n_invalid, B_min=min(Bs), B_max=max(Bs),
        n_reachable_B=len(reach), n_codes_per_B_at_16=Bs.count(16), max_gap=int(gaps.max()),
        max_rel_gap=float(rel.max()), gray_adjacent_1bit=adj, gray_roundtrip=rt, reachable_B_roundtrip=rtB,
        max_rel_error_unreachable_B=float(err), act_freq_after_repair=(ac / ac.sum()).round(4).tolist(),
        act_chi2_p=float(stats.chisquare(ac).pvalue)))


def _ga_job(args):
    from automl.ga import B_to_v, run_ga
    fkw, gkw, seed = args
    f = Synth(**fkw)
    r = run_ga(f, seed=seed, **gkw)
    h = r["history"]
    last = h[-1]["pop"]
    best_ever = max((i for g in h for i in g["pop"]), key=lambda i: i["fitness"])
    return dict(best=r["best"], regret=f.regret(r["best"]["B"], r["best"]["act"]),
                regret_best_ever=f.regret(best_ever["B"], best_ever["act"]), unique=len(f.seen), calls=f.n_calls,
                last_v=[i["v"] for i in last], last_act=[i["act"] for i in last],
                uniq_curve=[g["n_unique_pheno"] for g in h], max_curve=[g["max"] for g in h],
                mean_curve=[g["mean"] for g in h], arg_best=f.arg_best,
                lifetimes=_lifetimes(h), max_age=max(i["age"] for g in h for i in g["pop"]),
                pop_sizes=sorted({len(g["pop"]) for g in h}), n_repaired=r["n_repaired"])


def _lifetimes(h):
    seen = {}
    for g in h:
        for i in g["pop"]:
            seen.setdefault(i["id"], []).append(g["gen"])
    last_gen = h[-1]["gen"]
    return [len(v) for k, v in seen.items() if max(v) < last_gen]  # only individuals that already died


def _rs_job(args):
    fkw, n, seed = args
    f = Synth(**fkw)
    r = random_search(f, n, seed)
    return f.regret(r["B"], r["act"])


def pool_map(fn, jobs, procs=10):
    with Pool(procs) as p:
        return p.map(fn, jobs)


def bits2_mutation_stationary(pm):
    """Exact stationary law of the activation under mutation only (bits2 code): flip each bit w.p. pm, 11 -> uniform."""
    P = np.zeros((3, 3))
    for a in range(3):
        for flip in range(4):
            pr = (pm if flip & 2 else 1 - pm) * (pm if flip & 1 else 1 - pm)
            b = a ^ flip
            if b == 3:
                P[a] += pr / 3
            else:
                P[a, b] += pr
    w, V = np.linalg.eig(P.T)
    st = np.real(V[:, np.argmin(np.abs(w - 1))])
    return (st / st.sum()).tolist()


def t_ga_flat(n_runs=3000, gens=60):
    """Constant fitness -> every operator bias shows up as a drift of the gene distribution.
    Individuals of one run are correlated (drift), so I take ONE random individual per run (independent samples)."""
    out = {}
    for name, gkw in {"ternary act locus (default)": dict(),
                      "bits2 act code + repair (first version)": dict(act_code="bits2", pm=1 / 12),
                      "bits2, mutation only (pc=0)": dict(act_code="bits2", pm=1 / 12, pc=0.0)}.items():
        runs = pool_map(_ga_job, [(dict(kind="const"), dict(gkw, generations=gens), s) for s in range(n_runs)])
        rng = np.random.default_rng(5)
        pick = [int(rng.integers(len(r["last_v"]))) for r in runs]
        v = np.array([r["last_v"][k] for r, k in zip(runs, pick)])
        a = [r["last_act"][k] for r, k in zip(runs, pick)]
        ac = np.array([a.count(x) for x in ACTS])
        h = np.bincount(v // 128, minlength=8)
        out[name] = dict(act_freq=(ac / ac.sum()).round(4).tolist(), act_chi2_p=float(stats.chisquare(ac).pvalue),
                         v_hist_8bins=h.tolist(), v_chi2_p=float(stats.chisquare(h).pvalue),
                         v_mean=float(v.mean()), v_mean_se=float(v.std() / np.sqrt(len(v))),
                         mean_unique_pheno_by_gen=np.array([r["uniq_curve"] for r in runs]).mean(0).round(2).tolist())
    log("ga_flat", dict(
        prediction="constant fitness: an unbiased GA keeps the gene distribution uniform: each act 1/3, B-code v "
                   "uniform on 0..1023 (mean 511.5). One random individual per run, 3000 runs, 60 generations. "
                   "For the bits2 code, theory (exact Markov chain of mutation + repair) predicts a drift to relu: "
                   "stationary law below",
        bits2_mutation_only_stationary_theory=[round(x, 4) for x in bits2_mutation_stationary(1 / 12)],
        n_runs=n_runs, generations=gens, results=out))


def t_ga_track():
    out = {}
    jobs = []
    for Bs in (16, 45, 200, 700, 1024):
        for best_act in ACTS:
            off = {a: (0.0 if a == best_act else -0.008) for a in ACTS}
            for s in range(40):
                jobs.append(((Bs, best_act), (dict(Bstar=Bs, off=off), dict(generations=30), s)))
    res = pool_map(_ga_job, [j[1] for j in jobs])
    for (key, _), r in zip(jobs, res):
        out.setdefault(key, []).append(r)
    rows = []
    for (Bs, ba), rs in out.items():
        d = np.array([abs(np.log2(r["best"]["B"]) - np.log2(Bs)) for r in rs])
        rows.append(dict(Bstar=Bs, act=ba, median_abs_log2_err=float(np.median(d)), q90_abs_log2_err=float(np.quantile(d, .9)),
                         act_correct=float(np.mean([r["best"]["act"] == ba for r in rs])),
                         median_found_B=float(np.median([r["best"]["B"] for r in rs]))))
    log("ga_track", dict(
        prediction="if the optimum moves (B* in {16, 45, 200, 700, 1024}, best act changes), the GA's pick moves with "
                   "it: median |log2 B_found - log2 B*| < 0.3 and the right activation in > 90% of 40 runs, also at "
                   "the boundaries 16 and 1024",
        rows=rows, worst_median_log2_err=max(r["median_abs_log2_err"] for r in rows),
        min_act_correct=min(r["act_correct"] for r in rows)))


def t_ga_age():
    runs = pool_map(_ga_job, [(dict(), dict(generations=30, elitism=False), s) for s in range(50)])
    runs_e = pool_map(_ga_job, [(dict(), dict(generations=30, elitism=True), s) for s in range(50)])
    lt = np.concatenate([r["lifetimes"] for r in runs])
    lte = np.concatenate([r["lifetimes"] for r in runs_e])
    # a super-fit individual: fitness 1.0 for one configuration in the initial population, 0.95 elsewhere
    from automl.ga import run_ga
    first = {}

    def f(B, a):
        if not first:
            first["k"] = (B, a)
        return 1.0 if (B, a) == first["k"] else 0.95
    r = run_ga(f, seed=3, generations=12, elitism=False)
    life = [g["gen"] for g in r["history"] if any(i["id"] == 0 for i in g["pop"])]
    first.clear()
    re_ = run_ga(f, seed=3, generations=12, elitism=True)
    life_e = [g["gen"] for g in re_["history"] if any(i["id"] == 0 for i in g["pop"])]
    log("ga_age", dict(
        prediction="age-based survivor selection: population size is constant; every individual that dies lived exactly "
                   "L = 3 generations after its birth generation (initial ones: 3 minus their staggered start age), "
                   "regardless of fitness; even a super-fit individual (fitness 1.0 vs 0.95) dies on schedule; "
                   "with the one-elite rule (my default) only the current best can live longer",
        pop_sizes=sorted({s for r in runs for s in r["pop_sizes"]}), max_age_seen=max(r["max_age"] for r in runs),
        lifetime_counts=np.bincount(lt).tolist(), lifetime_counts_elitism=np.bincount(lte).tolist(),
        superfit_alive_in_gens=life, superfit_alive_in_gens_elitism=life_e))


def _ga_variants():
    return {"GA default (age + 1 elite)": dict(),
            "GA pure age-based (no elite)": dict(elitism=False),
            "GA raw roulette": dict(scaling="raw"),
            "GA raw roulette, pure age": dict(scaling="raw", elitism=False),
            "GA uniform parents (no roulette)": dict(scaling="uniform"),
            "GA no mutation": dict(pm=0.0),
            "GA no crossover": dict(pc=0.0)}


def t_ga_ablation():
    allres = {}
    for fname, fkw in {"smooth bowl, noise 0.002": dict(Bstar=150, noise=0.002),
                       "sharp peak (c=0.05), no noise": dict(Bstar=150, c=0.05)}.items():
        allres[fname] = _ga_ablation_one(fkw)
    log("ga_ablation", dict(
        prediction="200 runs per variant. First prediction (pure age-based GA beats random search at equal unique "
                   "evaluations) FAILED in the first run; this led to the one-elite default. Current predictions: default "
                   "beats random search; pure age-based loses its best (success_best_ever >> success); raw roulette is "
                   "weaker (almost no selection pressure); no mutation loses diversity and does worse.",
        results=allres))


def _ga_ablation_one(fkw):
    res = {}
    for name, gkw in _ga_variants().items():
        rs = pool_map(_ga_job, [(dict(fkw, seed=s), dict(gkw, generations=30), s) for s in range(200)])
        res[name] = dict(median_regret=float(np.median([r["regret"] for r in rs])),
                         mean_regret=float(np.mean([r["regret"] for r in rs])),
                         success=float(np.mean([r["regret"] < 0.001 for r in rs])),
                         success_best_ever=float(np.mean([r["regret_best_ever"] < 0.001 for r in rs])),
                         regrets=[r["regret"] for r in rs],
                         mean_unique_evals=float(np.mean([r["unique"] for r in rs])),
                         final_pop_mean_fitness=float(np.mean([r["mean_curve"][-1] for r in rs])),
                         final_pop_mean_fitness_se=float(np.std([r["mean_curve"][-1] for r in rs]) / np.sqrt(len(rs))),
                         final_unique_pheno=float(np.mean([r["uniq_curve"][-1] for r in rs])),
                         mean_curve=np.array([r["mean_curve"] for r in rs]).mean(0).round(5).tolist(),
                         max_curve=np.array([r["max_curve"] for r in rs]).mean(0).round(5).tolist())
    dname = "GA default (age + 1 elite)"
    n_rs = int(round(res[dname]["mean_unique_evals"]))
    rr = pool_map(_rs_job, [(dict(fkw, seed=s), n_rs, 10_000 + s) for s in range(200)])
    res[f"random search ({n_rs} evals)"] = dict(median_regret=float(np.median(rr)), mean_regret=float(np.mean(rr)),
                                               success=float(np.mean(np.array(rr) < 0.001)),
                                               mean_unique_evals=n_rs)
    for name in list(res):
        if name.startswith("GA"):
            res[name]["vs_random_mannwhitney_p_less"] = float(stats.mannwhitneyu(res[name].pop("regrets"), rr,
                                                                                 alternative="less").pvalue)
    return res


# ===================================================================== BO ====
BO_VARIANTS = {
    "BO mine (log2 B, ARD, alpha 0.05)": dict(space="log2", kernel="ard", alpha=0.05),
    "BO package default (int B, iso, alpha 1e-6)": dict(space="int", kernel="default"),
    "BO log2 B + package kernel": dict(space="log2", kernel="default"),
    "BO int B + ARD": dict(space="int", kernel="ard", alpha=0.05),
}
BO_FUNCS = {
    "bowl B*=200": dict(Bstar=200),
    "boundary B*=16": dict(Bstar=16),
    "bowl B*=600, sigmoid best": dict(Bstar=600, off={"relu": -0.006, "tanh": -0.003, "sigmoid": 0.0}),
    "act only (B irrelevant)": dict(kind="act_only", off={"relu": -0.01, "tanh": 0.0, "sigmoid": -0.02}),
    "bowl B*=200 + noise 0.002": dict(Bstar=200, noise=0.002),
}


def _bo_job(args):
    from automl.bo import run_bo
    fkw, bkw, seed, n_init, n_iter = args
    f = Synth(**dict(fkw, seed=seed))
    r = run_bo(f, seed=seed, n_init=n_init, n_iter=n_iter, **bkw)
    h = r["history"]
    # best-so-far (by observed value) regret curve
    curve, best = [], None
    for p in h:
        if best is None or p["target"] > best[2]:
            best = (p["B"], p["act"], p["target"])
        curve.append(f.regret(best[0], best[1]))
    valid = all(B_MIN <= p["B"] <= B_MAX and isinstance(p["B"], int) and p["act"] in ACTS for p in h)
    dup = len(h) - len({(p["B"], p["act"]) for p in h})
    return dict(regret=f.regret(r["best"]["B"], r["best"]["act"]), curve=curve, valid=valid, dup=dup,
                n_probes=len(h), ls=r["length_scale"])


def _rs_curve(args):
    fkw, n, seed = args
    f = Synth(**dict(fkw, seed=seed))
    rng = np.random.default_rng(50_000 + seed)
    best, curve = None, []
    for _ in range(n):
        B, a = int(rng.integers(B_MIN, B_MAX + 1)), ACTS[int(rng.integers(3))]
        y = f(B, a)
        if best is None or y > best[2]:
            best = (B, a, y)
        curve.append(f.regret(best[0], best[1]))
    return curve


def t_bo_synth(n_runs=30, n_init=5, n_iter=25):
    out = {}
    for fname, fkw in BO_FUNCS.items():
        row = {}
        for vname, bkw in BO_VARIANTS.items():
            rs = pool_map(_bo_job, [(fkw, bkw, s, n_init, n_iter) for s in range(n_runs)])
            cur = np.array([r["curve"] for r in rs])
            row[vname] = dict(median_final_regret=float(np.median([r["regret"] for r in rs])),
                              mean_final_regret=float(np.mean([r["regret"] for r in rs])),
                              success=float(np.mean([r["regret"] < 0.001 for r in rs])),
                              all_valid=all(r["valid"] for r in rs), mean_dup=float(np.mean([r["dup"] for r in rs])),
                              mean_curve=cur.mean(0).round(5).tolist())
        rc = np.array(pool_map(_rs_curve, [(fkw, n_init + n_iter, s) for s in range(n_runs)]))
        row["random search"] = dict(median_final_regret=float(np.median(rc[:, -1])),
                                    mean_final_regret=float(rc[:, -1].mean()),
                                    success=float(np.mean(rc[:, -1] < 0.001)), mean_curve=rc.mean(0).round(5).tolist())
        out[fname] = row
    log("bo_synth", dict(
        prediction="with 30 evaluations, BO with log2 B + ARD finds the optimum region more often than random search on "
                   "every function (incl. a boundary optimum and a function where only the activation matters); the "
                   "package default (linear int B, one isotropic length scale) should struggle when the activation "
                   "matters but B differences are small; every proposal is a valid integer B and a valid category",
        n_runs=n_runs, budget=n_init + n_iter, results=out))


def t_bo_gp():
    """Direct checks of the GP and the acquisition on a small, known data set."""
    from automl.bo import make_bo, params_to_config
    from bayes_opt import acquisition
    f = Synth(Bstar=128)
    opt = make_bo(0, kernel="ard", alpha=1e-6)
    pts = [(16, "relu"), (64, "relu"), (256, "relu"), (1024, "relu"), (128, "tanh"), (512, "sigmoid"), (32, "tanh"),
           (90, "sigmoid")]
    for B, a in pts:
        opt.register(params={"log2B": np.log2(B), "act": a}, target=f(B, a))
    opt._gp.fit(opt.space.params, opt.space.target)
    X = opt.space.params
    mu, sd = opt._gp.predict(X, return_std=True)
    fit_err = float(np.max(np.abs(mu - opt.space.target)))
    # far from data vs at data: std
    grid = [{"log2B": x, "act": a} for x in np.linspace(4, 10, 61) for a in ACTS]
    G = np.array([opt.space.params_to_array(g) for g in grid])
    mg, sg = opt._gp.predict(G, return_std=True)
    # GP mean argmax and std argmax on the grid
    arg_mu = params_to_config(grid[int(mg.argmax())])
    arg_sd = params_to_config(grid[int(sg.argmax())])
    sug = {}
    for kappa in (0.0, 1000.0):
        o2 = make_bo(0, kernel="ard", alpha=1e-6)
        o2._acquisition_function = acquisition.UpperConfidenceBound(kappa=kappa)
        for B, a in pts:
            o2.register(params={"log2B": np.log2(B), "act": a}, target=f(B, a))
        sug[kappa] = params_to_config(o2.suggest())
    # same data, smoothing alpha: fit error grows
    o3 = make_bo(0, kernel="ard", alpha=0.5)
    for B, a in pts:
        o3.register(params={"log2B": np.log2(B), "act": a}, target=f(B, a))
    o3._gp.fit(o3.space.params, o3.space.target)
    fit_err_smooth = float(np.max(np.abs(o3._gp.predict(o3.space.params) - o3.space.target)))
    log("bo_gp", dict(
        prediction="with alpha ~ 0 the GP interpolates the 8 observations (max error < 1e-3 of the F1 range) and its std "
                   "is ~0 there and larger far away; a big alpha smooths (larger fit error); UCB with kappa = 0 proposes "
                   "the argmax of the GP mean (near the true optimum B*=128 relu), kappa = 1000 the argmax of the std",
        y_range=float(np.ptp(opt.space.target)), max_fit_err_alpha_1e6=fit_err, max_fit_err_alpha_05=fit_err_smooth,
        std_at_data_max=float(sd.max()), std_grid_max=float(sg.max()), argmax_mean=arg_mu, argmax_std=arg_sd,
        suggest_kappa0=sug[0.0], suggest_kappa1000=sug[1000.0], true_opt=f.arg_best))


def t_bo_scale():
    """Why the package default kernel is a problem here: one isotropic length scale over raw B and one-hot act."""
    from automl.bo import make_bo
    f = Synth(kind="bowl", Bstar=200, off={"relu": 0.0, "tanh": -0.01, "sigmoid": -0.02}, c=0.0005)
    rng = np.random.default_rng(1)
    pts = [(int(rng.integers(16, 1025)), ACTS[k % 3]) for k in range(15)]
    res = {}
    for name, kw, key in [("int B + package kernel", dict(space="int", kernel="default"), "B"),
                          ("log2 B + ARD (mine)", dict(space="log2", kernel="ard", alpha=1e-6), "log2B")]:
        o = make_bo(0, **kw)
        for B, a in pts:
            o.register(params={key: (B if key == "B" else np.log2(B)), "act": a}, target=f(B, a))
        o._gp.fit(o.space.params, o.space.target)
        q = [{key: (300 if key == "B" else np.log2(300)), "act": a} for a in ACTS]
        mu = o._gp.predict(np.array([o.space.params_to_array(x) for x in q]))
        res[name] = dict(length_scale=np.atleast_1d(o._gp.kernel_.get_params()["length_scale"]).round(3).tolist(),
                         pred_at_B300={a: float(m) for a, m in zip(ACTS, mu)},
                         pred_relu_minus_sigmoid=float(mu[0] - mu[1]))
    log("bo_scale", dict(
        prediction="true relu - sigmoid gap is 0.020 at every B. With raw B (16..1024) and ONE isotropic length "
                   "scale, the fitted length scale is in 'B units' (>> 1), so a one-hot change (distance sqrt 2) "
                   "barely moves the kernel and the GP mean nearly ignores the activation... unless the length scale "
                   "collapses; with log2 B + ARD the gap is recovered",
        true_gap=0.02, results=res))


# ============================================================ batching ====
def t_batching():
    import torch
    from automl.common import get_device, set_deterministic
    from automl.train import PROTOCOL, train_run
    set_deterministic()
    dev = get_device(allow_cpu=True)
    rng = np.random.default_rng(0)
    n = 7597
    X = torch.rand(n, 28, 28, device=dev)
    y = torch.as_tensor(rng.integers(0, 10, n), device=dev)
    counts = torch.zeros(n, dtype=torch.long, device=dev)
    sizes = []

    def hook(ep, idx):
        counts[idx] += 1
        sizes.append(len(idx))
    p = dict(PROTOCOL, max_epochs=200, patience=10 ** 9)
    r = train_run(X, y, X[:200], y[:200], 1000, "relu", 0, p, on_batch=hook)
    c = counts.cpu().numpy()
    exp = 200 * 7000 / n
    # B larger than the split
    small = train_run(X[:300], y[:300], X[:100], y[:100], 1024, "tanh", 0, dict(PROTOCOL, max_epochs=5))
    one = train_run(X[:16], y[:16], X[:16], y[:16], 16, "sigmoid", 0, dict(PROTOCOL, max_epochs=3))
    log("batching", dict(
        prediction="drop_last with a fresh permutation each epoch: B=1000 on n=7597 gives 7 batches of exactly 1000 "
                   "(597 samples skipped per epoch, different ones each time); over 200 epochs every sample is used "
                   "~184 times with Binomial spread (no sample starved); B > n trains with one full-split batch",
        batch_sizes=sorted(set(sizes)), steps_per_epoch=r["steps_per_epoch"], epochs=r["epochs"],
        uses_min=int(c.min()), uses_max=int(c.max()), uses_mean=float(c.mean()), uses_expected=exp,
        uses_sd=float(c.std()), binomial_sd=float(np.sqrt(200 * (7000 / n) * (1 - 7000 / n))),
        B_gt_n=dict(B=1024, n=300, B_eff=small["B_eff"], steps_per_epoch=small["steps_per_epoch"],
                    f1_finite=bool(np.isfinite(small["f1"]))),
        B_eq_n=dict(B=16, n=16, steps_per_epoch=one["steps_per_epoch"])))


def t_metric():
    import torch
    from sklearn.metrics import f1_score
    from automl.common import macro_f1
    rng = np.random.default_rng(0)
    errs = []
    cases = 0
    for k in range(300):
        n = int(rng.integers(5, 500))
        yt = rng.integers(0, 10, n)
        if k % 3 == 0:
            yt = rng.choice([0, 3, 7], n)  # classes missing from y_true
        yp = yt.copy() if k % 5 == 0 else rng.integers(0, 10, n)
        if k % 7 == 0:
            yp = np.full(n, 4)  # one class always predicted
        a = macro_f1(torch.as_tensor(yt), torch.as_tensor(yp))
        b = f1_score(yt, yp, average="macro", labels=list(range(10)), zero_division=0)
        errs.append(abs(a - b))
        cases += 1
    log("metric", dict(prediction="own macro-F1 == sklearn f1_score(average='macro', labels=0..9, zero_division=0) "
                                  "incl. missing classes and constant predictions",
                       n_cases=cases, max_abs_diff=float(max(errs))))


TESTS = dict(roulette=t_roulette, encoding=t_encoding, ga_flat=t_ga_flat, ga_track=t_ga_track, ga_age=t_ga_age,
             ga_ablation=t_ga_ablation, bo_synth=t_bo_synth, bo_gp=t_bo_gp, bo_scale=t_bo_scale,
             batching=t_batching, metric=t_metric)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default="all")
    a = ap.parse_args()
    names = list(TESTS) if a.tests == "all" else a.tests.split(",")
    for n in names:
        t = time.time()
        TESTS[n]()
        print(f"    ({n}: {time.time() - t:.1f}s)", flush=True)
