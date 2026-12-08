"""Bayesian Optimization with the `bayesian-optimization` package (v3.4.0, `bayes_opt`).

Search space given to the package:
  * "log2B": FloatParameter in [4, 10]; the objective uses B = round(2 ** log2B) (so B in [16, 1024], integer).
  * "act":   CategoricalParameter ["relu", "sigmoid", "tanh"]; v3 one-hot encodes it, and the kernel sees the
             argmax one-hot vector (`kernel_transform`), so the GP only ever sees valid categories.
Why not the package's native IntParameter for B? It works (B is rounded inside the kernel), but B then lives on
[16, 1024] while each one-hot coordinate lives on {0, 1}. The package's default kernel is an isotropic
Matern(nu=2.5) with ONE length scale and no input scaling, so after fitting (length scale ~ hundreds of B units)
the activation dimension becomes nearly invisible. I use (a) log2 B, which matches how F1 changes with B and puts
B on a range of 6, and (b) an ARD Matern kernel (one length scale per input dimension). Both choices are tested
against the package default on synthetic functions and on the measured landscape (automl/replay.py).
Noise: F1 at a fixed seed is a deterministic but rugged function; the GP gets alpha (noise variance in the
normalised-y units, because the package uses normalize_y=True). Default alpha here = 0.05 (package: 1e-6).
Duplicates: different log2B values round to the same B, and the acquisition can re-propose a point, so
allow_duplicate_points=True; the black box is cached, so a duplicate costs no training.
"""
import io
import contextlib

import numpy as np
from bayes_opt import BayesianOptimization, acquisition
from sklearn.gaussian_process.kernels import Matern

from automl.common import ACTS, B_MAX, B_MIN


def x_to_B(log2B):
    return int(min(B_MAX, max(B_MIN, round(2.0 ** float(log2B)))))


def make_bo(seed, space="log2", kernel="ard", alpha=0.05, acq="ucb", kappa=2.576, xi=0.01, verbose=0, f=None):
    if space == "log2":
        pbounds = {"log2B": (4.0, 10.0), "act": list(ACTS)}
    elif space == "int":  # the package's native integer parameter, linear B
        pbounds = {"B": (B_MIN, B_MAX, int), "act": list(ACTS)}
    else:
        raise ValueError(space)
    if acq == "ucb":
        af = acquisition.UpperConfidenceBound(kappa=kappa)
    elif acq == "ei":
        af = acquisition.ExpectedImprovement(xi=xi)
    else:
        raise ValueError(acq)
    opt = BayesianOptimization(f=f, pbounds=pbounds, acquisition_function=af, random_state=seed,
                               verbose=verbose, allow_duplicate_points=True)
    if kernel == "ard":
        dim = opt.space.dim  # 1 + 3 one-hot columns
        opt.set_gp_params(kernel=Matern(nu=2.5, length_scale=np.ones(dim), length_scale_bounds=(1e-2, 1e4)),
                          alpha=alpha)
    elif kernel == "iso":
        opt.set_gp_params(alpha=alpha)  # package default kernel, only alpha changed
    elif kernel == "default":
        pass  # exactly the package defaults (isotropic Matern 2.5, alpha 1e-6)
    else:
        raise ValueError(kernel)
    return opt


def params_to_config(params):
    B = x_to_B(params["log2B"]) if "log2B" in params else int(params["B"])
    return B, params["act"]


def run_bo(fitness, seed=0, n_init=5, n_iter=25, capture=False, callback=None, **kw):
    """fitness(B, act) -> float. Returns history (one record per probe) and the package's progress table."""
    hist = []

    def obj(**params):
        B, act = params_to_config(params)
        y = float(fitness(B, act))
        rec = dict(i=len(hist), B=B, act=act, target=y,
                   x=float(params.get("log2B", params.get("B"))), phase="init" if len(hist) < n_init else "bo")
        hist.append(rec)
        if callback:
            callback(rec)
        return y

    opt = make_bo(seed, f=obj, verbose=2 if capture else 0, **kw)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if capture else contextlib.nullcontext():
        opt.maximize(init_points=n_init, n_iter=n_iter)
    best = opt.max
    B, act = params_to_config(best["params"])
    try:
        ls = opt._gp.kernel_.get_params().get("length_scale")
        ls = np.atleast_1d(ls).tolist()
    except Exception:
        ls = None
    return dict(history=hist, best=dict(B=B, act=act, fitness=float(best["target"])), progress=buf.getvalue(),
                length_scale=ls, opt=opt)
