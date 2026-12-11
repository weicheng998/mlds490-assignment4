"""All figures and all numbers quoted in the report, from logged results only (no training).
-> results/figures/*.png, results/summary.json, results/landscape/table.csv
usage: python -m automl.plot
"""
import glob
import json
import os
import warnings

import numpy as np

from automl.common import ACTS, B_MAX, B_MIN, RESULTS, read_jsonl, save_json
from automl.train import PROTOCOL, protocol_id

warnings.filterwarnings("ignore")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIG = os.path.join(RESULTS, "figures")
COL = {"relu": "#1f77b4", "sigmoid": "#d62728", "tanh": "#2ca02c"}
NB = B_MAX - B_MIN + 1
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
S = {}  # summary


def J(p):
    return json.load(open(os.path.join(RESULTS, p)))


def ex(p):
    return os.path.exists(os.path.join(RESULTS, p))


def label(ax, s):
    ax.set_title(f"({s}) " + ax.get_title())


# ------------------------------------------------------------------ table ----
def load_compact(seeds=(0, 1, 2, 3, 4)):
    pid = protocol_id(PROTOCOL)
    keys = ["f1", "f1_ep10", "best_epoch", "best_steps", "epochs", "wall", "f1_max", "hit_cap"]
    A = {k: np.full((len(seeds), 3, NB), np.nan) for k in keys}
    rows = []
    gpus = {}
    for p in sorted(glob.glob(os.path.join(RESULTS, "evals", "table_*.jsonl"))):
        for r in read_jsonl(p):
            if r.get("pid") != pid or r["seed"] not in seeds:
                continue
            i, a, b = seeds.index(r["seed"]), ACTS.index(r["act"]), r["B"] - B_MIN
            vf = r["curve"]["val_f1"]
            vals = dict(f1=r["f1"], f1_ep10=vf[9] if len(vf) >= 10 else np.nan, best_epoch=r["best_epoch"],
                        best_steps=r["best_steps"], epochs=r["epochs"], wall=r["wall"], f1_max=r["f1_max"],
                        hit_cap=float(r["hit_cap"]))
            for k in keys:
                A[k][i, a, b] = vals[k]
            gpus[r["gpu"]] = gpus.get(r["gpu"], 0) + 1
            rows.append((r["act"], r["B"], r["seed"], r["f1"], r["best_epoch"], r["best_steps"], r["epochs"], r["wall"],
                         r["gpu"]))
    os.makedirs(os.path.join(RESULTS, "landscape"), exist_ok=True)
    with open(os.path.join(RESULTS, "landscape", "table.csv"), "w") as f:
        f.write("act,B,seed,val_f1,best_epoch,best_steps,epochs,wall_s,gpu\n")
        for r in sorted(rows):
            f.write(",".join(str(x) for x in r) + "\n")
    return A, gpus


def smooth_logB(y, w=0.12):
    """mean over B' with |log2 B' - log2 B| <= w (ignores NaN)."""
    lb = np.log2(np.arange(B_MIN, B_MAX + 1))
    out = np.full_like(y, np.nan, dtype=float)
    for k in range(len(y)):
        m = np.abs(lb - lb[k]) <= w
        v = y[m]
        v = v[np.isfinite(v)]
        if len(v):
            out[k] = v.mean()
    return out


# --------------------------------------------------------------- figures ----
def fig_landscape(A):
    F = A["f1"]
    Bs = np.arange(B_MIN, B_MAX + 1)
    n_done = (~np.isnan(F)).sum(axis=(1, 2)).tolist()
    S["table_n_done_per_seed"] = n_done
    full = [k for k in range(F.shape[0]) if not np.isnan(F[k]).any()]
    S["n_seeds"] = len(full)
    S["seeds_used"] = full
    F = F[full] if len(full) >= 1 else F
    mean3 = np.nanmean(F, axis=0)
    sd3 = np.nanstd(F, axis=0, ddof=1) if len(full) > 1 else np.full_like(F[0], 0.003)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35))
    for a, name in enumerate(ACTS):
        ax[0].scatter(Bs, F[0, a], s=1.2, color=COL[name], alpha=0.25, lw=0)
        ax[0].plot(Bs, smooth_logB(mean3[a]), color=COL[name], lw=1.4, label=name)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("mini-batch size B")
    ax[0].set_ylabel("validation macro-F1")
    ax[0].set_title(f"seed 0 (dots), {len(full)}-seed mean (lines)")
    ax[0].legend(loc="lower left", frameon=False)
    ax[0].set_ylim(0.935, 0.975)
    # noise
    for a, name in enumerate(ACTS):
        ax[1].plot(Bs, smooth_logB(sd3[a], 0.25), color=COL[name], lw=1.2)
    gap = {}
    for a, name in enumerate(ACTS):
        gap[name] = float(np.nanmax(smooth_logB(mean3[a])))
    sd_med = float(np.nanmedian(sd3))
    ax[1].axhline(sd_med, color="k", ls="--", lw=0.8)
    ax[1].text(17, sd_med * 0.955, f"median SD {sd_med:.4f}", fontsize=7, va="top")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("B")
    ax[1].set_ylabel("seed-to-seed SD of F1")
    ax[1].set_title(f"noise floor: SD over {len(full)} seeds")
    # fixed epochs vs convergence (relu only for clarity + all acts thin)
    E10 = np.nanmean(A["f1_ep10"][full], axis=0)
    for a, name in enumerate(ACTS):
        ax[2].plot(Bs, smooth_logB(E10[a]), color=COL[name], lw=1.0, ls=":")
        ax[2].plot(Bs, smooth_logB(mean3[a]), color=COL[name], lw=1.0)
    ax[2].set_xscale("log", base=2)
    ax[2].set_xlabel("B")
    ax[2].set_ylabel("validation macro-F1")
    ax[2].set_title("10 epochs (dotted) vs convergence")
    ax[2].legend([Line2D([], [], color="k", ls=":"), Line2D([], [], color="k")], ["10 epochs", "convergence"],
                 frameon=False, loc="lower left")
    for i, x in enumerate(ax):
        label(x, "abc"[i])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_landscape.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    # numbers
    S["noise_sd_median"] = sd_med
    S["noise_sd_q90"] = float(np.nanquantile(sd3, 0.9))
    best_by_act = {}
    for a, name in enumerate(ACTS):
        k = int(np.nanargmax(mean3[a]))
        best_by_act[name] = dict(B=int(Bs[k]), mean3=float(mean3[a, k]), smooth_max=gap[name])
    S["landscape_best_by_act"] = best_by_act
    ka = np.unravel_index(np.nanargmax(mean3), mean3.shape)
    S["landscape_best_mean3"] = dict(act=ACTS[ka[0]], B=int(Bs[ka[1]]), f1=float(mean3[ka]), sd=float(sd3[ka]))
    k0 = np.unravel_index(np.nanargmax(F[0]), F[0].shape)
    S["landscape_best_seed0"] = dict(act=ACTS[k0[0]], B=int(Bs[k0[1]]), f1=float(F[0][k0]),
                                     mean3=float(mean3[k0]))
    # how many configs are "within noise" of the best 3-seed mean: mean >= best - 2*SE_diff
    se = sd_med / np.sqrt(max(len(full), 1))
    thr = float(mean3[ka] - 2 * np.sqrt(2) * se)
    S["n_within_noise_of_best"] = int(np.nansum(mean3 >= thr))
    S["within_noise_threshold"] = thr
    S["within_noise_by_act"] = {n: int(np.nansum(mean3[a] >= thr)) for a, n in enumerate(ACTS)}
    S["within_noise_maxB_relu"] = int(Bs[np.flatnonzero(mean3[0] >= thr)].max()) if np.nansum(mean3[0] >= thr) else None
    # range of F1 across the landscape
    S["landscape_mean3_min"] = float(np.nanmin(mean3))
    S["landscape_mean3_max"] = float(np.nanmax(mean3))
    # small vs large B, per act (B<=32 vs B>=512)
    S["f1_smallB_largeB"] = {n: dict(small=float(np.nanmean(mean3[a, :17])), large=float(np.nanmean(mean3[a, 496:])))
                             for a, n in enumerate(ACTS)}
    S["f1_ep10_smallB_largeB"] = {n: dict(small=float(np.nanmean(E10[a, :17])), large=float(np.nanmean(E10[a, 496:])))
                                  for a, n in enumerate(ACTS)}
    S["epochs_to_best_median_by_act_B16_B1024"] = {
        n: [float(np.nanmedian(A["best_epoch"][:, a, 0])), float(np.nanmedian(A["best_epoch"][:, a, -1]))]
        for a, n in enumerate(ACTS)}
    S["n_hit_cap"] = int(np.nansum(A["hit_cap"]))
    S["wall_total_hours"] = float(np.nansum(A["wall"]) / 3600)
    S["wall_median_s"] = float(np.nanmedian(A["wall"]))
    S["max_epochs_seen"] = float(np.nanmax(A["epochs"]))
    return mean3, sd3


def fig_ga(mean3):
    h = [json.loads(l) for l in open(os.path.join(RESULTS, "search", "ga_s0", "history.jsonl"))]
    hp = [json.loads(l) for l in open(os.path.join(RESULTS, "search", "gapure_s0", "history.jsonl"))] \
        if ex("search/gapure_s0/history.jsonl") else None
    fin = J("final/final_ga.json") if ex("final/final_ga.json") else None
    fig = plt.figure(figsize=(7.2, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.45, 1])
    ax0 = fig.add_subplot(gs[0])
    g = [r["gen"] for r in h]
    ax0.plot(g, [r["max"] for r in h], "-", color="k", lw=1.3, label="highest (age + elite)")
    ax0.plot(g, [r["mean"] for r in h], "-", color="tab:orange", lw=1.3, label="average (age + elite)")
    if hp:
        ax0.plot([r["gen"] for r in hp], [r["max"] for r in hp], "--", color="k", lw=0.8, label="highest (pure age)")
        ax0.plot([r["gen"] for r in hp], [r["mean"] for r in hp], "--", color="tab:orange", lw=0.8,
                 label="average (pure age)")
    ax0.set_xlabel("generation")
    ax0.set_ylabel("fitness = validation macro-F1")
    ax0.set_title("fitness per generation")
    ax0.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.5)
    ax0.set_ylim(None, ax0.get_ylim()[1] + 0.006)
    label(ax0, "a")
    # genealogy (non-standard)
    ax1 = fig.add_subplot(gs[1])
    pos = {}
    fl = [i["fitness"] for r in h for i in r["pop"]]
    lo, hi = np.quantile(fl, 0.05), max(fl)
    for r in h:
        for i in r["pop"]:
            pos.setdefault(i["id"], []).append((r["gen"], i["B"], i["act"], i["fitness"], i["age"]))
    for r in h:
        for i in r["pop"]:
            if i["born"] == r["gen"] and i["parents"]:
                for p in set(i["parents"]):
                    if p in pos:
                        pg = [x for x in pos[p] if x[0] == r["gen"] - 1]
                        if pg:
                            ax1.plot([r["gen"] - 1, r["gen"]], [pg[0][1], i["B"]], color="0.6", lw=0.35, alpha=0.6,
                                     zorder=1)
    for iid, tr in pos.items():
        gg = [x[0] for x in tr]
        ax1.plot(gg, [x[1] for x in tr], color=COL[tr[0][2]], lw=0.6, alpha=0.5, zorder=2)
        for (gen, B, act, f, age) in tr:
            c = np.clip((f - lo) / (hi - lo + 1e-12), 0, 1)
            ax1.scatter(gen, B, s=6 + 9 * min(age, 3), color=COL[act], alpha=0.25 + 0.75 * c, lw=0, zorder=3)
    ax1.set_yscale("log", base=2)
    ax1.set_xlabel("generation")
    ax1.set_ylabel("B (log scale)")
    ax1.set_title("genealogy (size: age, shade: fitness)")
    ax1.legend([Line2D([], [], marker="o", ls="", color=COL[a]) for a in ACTS], ACTS, frameon=False, ncol=3,
               loc="upper right", fontsize=6.5)
    label(ax1, "b")
    ax2 = fig.add_subplot(gs[2])
    if fin:
        _final_panel(ax2, fin, "GA")
    label(ax2, "c")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_ga.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    sm = J("search/ga_s0/summary.json")
    S["ga"] = dict(best=sm["best"], n_unique_trained=sm["n_unique_trained"], n_evaluations=sm["n_evaluations"],
                   best_epoch=sm["best_epoch"], best_steps=sm["best_steps"], wall_total_min=sm["wall_total"] / 60,
                   gen0_max=h[0]["max"], gen0_mean=h[0]["mean"], last_max=h[-1]["max"], last_mean=h[-1]["mean"],
                   generations=len(h) - 1, best_ever=max(i["fitness"] for r in h for i in r["pop"]),
                   last_unique_pheno=h[-1]["n_unique_pheno"],
                   last_pop=sorted([(i["act"], i["B"], round(i["fitness"], 4)) for i in h[-1]["pop"]], key=lambda x: -x[2]))
    if hp:
        smp = J("search/gapure_s0/summary.json")
        S["ga_pure"] = dict(best=smp["best"], best_ever=max(i["fitness"] for r in hp for i in r["pop"]),
                            n_unique_trained=smp["n_unique_trained"], last_max=hp[-1]["max"], last_mean=hp[-1]["mean"])
    b = sm["best"]
    S["ga"]["best_mean3"] = float(mean3[ACTS.index(b["act"]), b["B"] - B_MIN])


def _final_panel(ax, fin, who):
    for r in fin["rows"]:
        c = r["train_f1_curve"]
        ax.plot(np.arange(1, len(c) + 1), c, lw=0.9, alpha=0.8, label=f"seed {r['seed']}: test F1 {r['test_f1']:.4f}")
    ax.set_xlabel("training epoch (train + validation data)")
    ax.set_ylabel("training macro-F1")
    ax.set_title(f"{who} final: {fin['act']}, B={fin['B']}, {fin['steps']} steps")
    ax.legend(frameon=False, fontsize=5.8, loc="lower right")
    lo = min(min(r["train_f1_curve"][1:] or r["train_f1_curve"]) for r in fin["rows"])
    ax.set_ylim(max(0.85, lo - 0.01), 1.0)


def bo_replay_states():
    """Re-run the live BO offline with its cached values; returns per-iteration GP state on a grid (for fig 3)."""
    from automl.bo import make_bo, params_to_config
    hist = [json.loads(l) for l in open(os.path.join(RESULTS, "search", "bo_s0", "history.jsonl"))]
    cache = {(r["B"], r["act"]): r["target"] for r in hist}
    sm = J("search/bo_s0/summary.json")
    st = sm["settings"]
    probes = []

    def f(**p):
        B, a = params_to_config(p)
        probes.append((B, a))
        return cache[(B, a)]
    from bayes_opt import acquisition
    opt = make_bo(sm["seed"], space=st["space"], kernel=st["kernel"], alpha=st["alpha"], acq=st["acq"],
                  kappa=st["kappa"], f=f)
    try:
        opt.maximize(init_points=st["n_init"], n_iter=st["n_iter"])
    except KeyError:
        pass  # diverged from the live run: a proposal that the live run never evaluated
    same = sum(1 for p, r in zip(probes, hist) if p == (r["B"], r["act"]))
    # GP posterior at the end, on a grid
    xs = np.linspace(4, 10, 121)
    opt._gp.fit(opt.space.params, opt.space.target)
    post = {}
    for a in ACTS:
        G = np.array([opt.space.params_to_array({"log2B": x, "act": a}) for x in xs])
        mu, sd = opt._gp.predict(G, return_std=True)
        post[a] = (mu, sd)
    return hist, same, xs, post


def fig_bo(mean3):
    hist, same, xs, post = bo_replay_states()
    fin = J("final/final_bo.json") if ex("final/final_bo.json") else None
    fig = plt.figure(figsize=(7.2, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.2, 1])
    ax0 = fig.add_subplot(gs[0])
    it = np.arange(1, len(hist) + 1)
    seen = set()
    for k, r in enumerate(hist):
        dup = (r["B"], r["act"]) in seen
        seen.add((r["B"], r["act"]))
        ax0.scatter(k + 1, r["B"], color=COL[r["act"]], s=14, marker="o" if not dup else "x", lw=0.8 if dup else 0,
                    zorder=3)
    ax0.axvline(5.5, color="0.5", ls=":", lw=0.8)
    ax0.text(1, 700, "random\ninit", fontsize=6)
    ax0.set_yscale("log", base=2)
    ax0.set_xlabel("probe number")
    ax0.set_ylabel("B probed (log scale)")
    ax0.set_title("progress (x = repeat)")
    axr = ax0.twinx()
    best = np.maximum.accumulate([r["target"] for r in hist])
    axr.plot(it, best, color="k", lw=1)
    axr.set_ylabel("best F1 so far", fontsize=7)
    axr.tick_params(labelsize=6)
    from matplotlib.ticker import MaxNLocator
    axr.yaxis.set_major_locator(MaxNLocator(4))
    axr.grid(False)
    label(ax0, "a")
    ax1 = fig.add_subplot(gs[1])
    Bs = np.arange(B_MIN, B_MAX + 1)
    for a in ACTS:
        mu, sd = post[a]
        ax1.plot(2 ** xs, mu, color=COL[a], lw=1.2, label=f"GP mean, {a}")
        ax1.fill_between(2 ** xs, mu - 2 * sd, mu + 2 * sd, color=COL[a], alpha=0.12, lw=0)
        ax1.plot(Bs, smooth_logB(mean3[ACTS.index(a)]), color=COL[a], lw=0.7, ls="--")
        pts = [(r["B"], r["target"]) for r in hist if r["act"] == a]
        ax1.scatter([p[0] for p in pts], [p[1] for p in pts], color=COL[a], s=12, edgecolor="k", lw=0.4, zorder=4)
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0.925, 0.98)
    ax1.set_xlabel("B")
    ax1.set_ylabel("validation macro-F1")
    ax1.set_title("final GP vs. measured landscape")
    ax1.legend(frameon=False, fontsize=6, loc="lower left")
    label(ax1, "b")
    ax2 = fig.add_subplot(gs[2])
    if fin:
        _final_panel(ax2, fin, "BO")
    label(ax2, "c")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_bo.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    sm = J("search/bo_s0/summary.json")
    b = sm["best"]
    first_best = next(k for k, r in enumerate(hist) if r["target"] == b["fitness"]) + 1
    S["bo"] = dict(best=b, n_probes=len(hist), n_unique=len({(r["B"], r["act"]) for r in hist}),
                   probe_first_best=first_best, length_scale=sm["length_scale"], wall_total_min=sm["wall_total"] / 60,
                   best_epoch=sm["best_epoch"], best_steps=sm["best_steps"], offline_replay_same_probes=same,
                   best_mean3=float(mean3[ACTS.index(b["act"]), b["B"] - B_MIN]),
                   probes=[(r["act"], r["B"], round(r["target"], 4)) for r in hist])


def fig_validation():
    """Synthetic tests (GA and BO) + replay on the measured landscape."""
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.5), gridspec_kw=dict(width_ratios=[0.95, 1.2, 1.25]))
    # (a) flat test: activation frequency
    fl = J("validation/ga_flat.json")
    names = list(fl["results"])
    short = {names[0]: "3-valued\n(default)", names[1]: "2-bit\n+repair", names[2]: "2-bit,\nmut.only"}
    x = np.arange(len(names))
    for k, a in enumerate(ACTS):
        ax[0].bar(x + (k - 1) * 0.26, [fl["results"][n]["act_freq"][k] for n in names], 0.26, color=COL[a], label=a)
    ax[0].axhline(1 / 3, color="k", lw=0.8, ls="--")
    th = fl["bits2_mutation_only_stationary_theory"][0]
    ax[0].plot([2 - 0.39, 2 - 0.13], [th, th], color="k", lw=1.5)
    ax[0].text(1.1, th + 0.012, f"theory {th:.3f}", fontsize=6)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([short[n] for n in names], fontsize=5.3)
    ax[0].tick_params(axis="x", pad=1)
    ax[0].set_ylim(0.2, 0.5)
    ax[0].set_ylabel("share in final population")
    ax[0].set_title("GA on a FLAT function:\nactivation drift", fontsize=7.5)
    ax[0].legend(frameon=False, fontsize=5.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                 handlelength=0.8, columnspacing=0.6)
    # (b) GA ablation success
    ab = J("validation/ga_ablation.json")["results"]
    fn = list(ab)
    vn = [v for v in ab[fn[0]]]
    vshort = [v.replace("GA ", "").replace(" (age + 1 elite)", "\n(age+elite)").replace("pure age-based (no elite)", "pure age")
              .replace("random search", "random").replace(" evals)", ")").replace("raw roulette", "raw roul.")
              .replace("no crossover", "no xover").replace("no mutation", "no mut.") for v in vn]
    y = np.arange(len(vn))
    for k, f in enumerate(fn):
        vals = [ab[f].get(v, ab[f].get([u for u in ab[f] if u.startswith("random")][0]))["success"]
                if not v.startswith("random") else ab[f][[u for u in ab[f] if u.startswith("random")][0]]["success"]
                for v in vn]
        ax[1].barh(y + (k - 0.5) * 0.38, vals, 0.38, color=["#7f7f7f", "#bcbd22"][k],
                   label=["smooth + noise", "sharp peak"][k])
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(vshort, fontsize=5.8)
    ax[1].invert_yaxis()
    ax[1].set_xlabel("success rate (regret < 0.001), 200 runs")
    ax[1].set_title("GA ablations, synthetic F1-like", fontsize=7.5)
    ax[1].set_xlim(0, 1.3)
    ax[1].set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax[1].legend(frameon=False, fontsize=5.5, loc="center right", bbox_to_anchor=(1.0, 0.55))
    # (c) BO synthetic success heatmap
    bs = J("validation/bo_synth.json")["results"]
    fns = list(bs)
    vns = list(bs[fns[0]])
    M = np.array([[bs[f][v]["success"] for f in fns] for v in vns])
    ax[2].imshow(M, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax[2].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.8,
                       color="w" if M[i, j] > 0.6 else "k")
    ax[2].set_xticks(range(len(fns)))
    ax[2].set_xticklabels([f.replace("bowl ", "").replace(", sigmoid best", "\nsigm. best").replace(" + noise", "\n+noise")
                           .replace("act only (B irrelevant)", "act\nonly").replace("boundary ", "") for f in fns],
                          fontsize=5.5, rotation=35, ha="right")
    ax[2].set_yticks(range(len(vns)))
    ax[2].set_yticklabels([v.replace("BO ", "").replace("mine (log2 B, ARD, alpha 0.05)", "mine: log2B+ARD")
                           .replace("package default (int B, iso, alpha 1e-6)", "pkg default")
                           .replace("log2 B + package kernel", "log2B+pkg kernel") for v in vns], fontsize=5.8)
    ax[2].grid(False)
    ax[2].set_title("BO success rate (30 runs, 30 evals)", fontsize=7.5)
    for i, a_ in enumerate(ax):
        label(a_, "abc"[i])
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig4_validation.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_compare():
    rp = J("validation/replay.json")
    ind = rp.get("independent_seeds", [1, 2])
    it = f"{ind[0]}-{ind[-1]}"
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.2, 1]))
    sty = {"GA (default: age + 1 elite)": ("k", "-"), "GA pure age-based": ("k", ":"),
           "BO (mine: log2 B, ARD, UCB)": ("tab:purple", "-"), "BO EI": ("tab:purple", "--"),
           "BO package default": ("tab:purple", ":"), "random search (80)": ("tab:orange", "-")}
    for m, (c, ls) in sty.items():
        if m not in rp["methods"]:
            continue
        r = rp["methods"][m]
        med = np.array(r["curve_median"])
        n = np.arange(1, len(med) + 1)
        ax[0].plot(n, med, color=c, ls=ls, lw=1.2, label=m.replace(" (default: age + 1 elite)", " (mine)")
                   .replace(" (mine: log2 B, ARD, UCB)", " UCB (mine)"))
        if m in ("GA (default: age + 1 elite)", "BO (mine: log2 B, ARD, UCB)", "random search (80)"):
            ax[0].fill_between(n, r["curve_q25"], r["curve_q75"], color=c, alpha=0.1, lw=0)
    ax[0].axhline(rp["exhaustive_seed0"]["ind"], color="tab:green", lw=1, ls="--", label="exhaustive search (3027)")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("distinct configurations trained (cost)")
    ax[0].set_ylabel(f"F1 of pick on unseen seeds {it}")
    ax[0].set_title("100 replays per method: median (+ IQR)")
    ax[0].legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=5.8, ncol=2, loc="lower right")
    label(ax[0], "a")
    # where the picks land (non-standard: pick distribution on the landscape)
    ms = [m for m in ["GA (default: age + 1 elite)", "GA pure age-based", "BO (mine: log2 B, ARD, UCB)", "BO EI",
                      "BO package default", "random search (40)", "random search (80)"] if m in rp["methods"]]
    for k, m in enumerate(ms):
        r = rp["methods"][m]
        tp = r["top_picks"]
        tot = sum(c for _, c in tp)
        for name, c in tp:
            a, B = name.split()
            ax[1].scatter(int(B), k, s=8 + 1.6 * c, color=COL[a], alpha=0.75, lw=0)
        ax[1].text(1100, k, f"{r['ind_mean']:.4f}", va="center", fontsize=6)
    ax[1].set_yticks(range(len(ms)))
    ax[1].set_yticklabels([m.replace(" (default: age + 1 elite)", " (mine)").replace(" (mine: log2 B, ARD, UCB)", " UCB (mine)")
                           for m in ms], fontsize=6)
    ax[1].invert_yaxis()
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlim(14, 2600)
    ax[1].set_xlabel("B of the pick (dot size = how many of 100 runs; 6 most common)")
    ax[1].set_title(f"where picks land (right: mean F1, seeds {it})")
    label(ax[1], "b")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_compare.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    S["replay"] = {k: v for k, v in rp.items() if k != "methods"}
    ind = rp.get("independent_seeds", [1, 2])
    S["ind_seeds_text"] = f"{ind[0]}–{ind[-1]}" if len(ind) > 1 else str(ind[0])
    S["replay"]["methods"] = {m: {k: v for k, v in r.items() if not k.startswith("curve")} for m, r in rp["methods"].items()}


def fig_checks(A):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25))
    if ex("validation/patience.json"):
        p = J("validation/patience.json")
        x = [r["f1_p10"] for r in p["rows"]]
        y = [r["f1_p50"] for r in p["rows"]]
        ax[0].scatter(x, y, s=8, c=[COL[r["act"]] for r in p["rows"]], lw=0)
        lo, hi = min(x + y) - 0.002, max(x + y) + 0.002
        ax[0].plot([lo, hi], [lo, hi], "k-", lw=0.6)
        sd = S.get("noise_sd_median", 0.003)
        ax[0].fill_between([lo, hi], [lo - sd, hi - sd], [lo + sd, hi + sd], color="0.5", alpha=0.15, lw=0,
                           label="± 1 seed SD")
        ax[0].set_xlabel("F1, patience 10 (used)")
        ax[0].set_ylabel("F1, patience 50 (same run)")
        ax[0].set_title("is 'convergence' converged?")
        ax[0].legend(frameon=False, loc="upper left")
    if ex("validation/lrscale.json"):
        l = J("validation/lrscale.json")["f1_by_act_B"]
        mean3 = np.nanmean(A["f1"], axis=0)
        for a in ACTS:
            Bs = sorted(int(b) for b in l[a])
            ax[1].plot(Bs, [l[a][str(b)] for b in Bs], "o-", color=COL[a], ms=2.5, lw=1, label=f"{a}: lr ∝ B")
            ax[1].plot(Bs, [mean3[ACTS.index(a), b - B_MIN] for b in Bs], "--", color=COL[a], lw=0.8)
        ax[1].set_xscale("log", base=2)
        ax[1].set_xlabel("B")
        ax[1].set_ylabel("validation macro-F1")
        ax[1].set_title("lr ∝ B (solid) vs fixed lr (dashed)")
        ax[1].legend(frameon=False, fontsize=6)
    # rule check / final
    rules = sorted(glob.glob(os.path.join(RESULTS, "final", "rule_*.json")))
    if rules:
        labels, vals, errs = [], [], []
        for k, path in enumerate(rules):
            r = json.load(open(path))
            for j, key in enumerate(["val_f1_early_stopping", "val_f1_same_steps", "val_f1_same_epochs"]):
                ax[2].errorbar(k + (j - 1) * 0.22, r[key + "_mean"], yerr=r[key + "_sd"], fmt="o", ms=3,
                               color=["k", "tab:blue", "tab:orange"][j],
                               label=["early stopping (reference)", "same # steps", "same # epochs (used)"][j] if k == 0 else None)
            labels.append(f"{r['act']}\nB={r['B']}")
        ax[2].set_xticks(range(len(rules)))
        ax[2].set_xticklabels(labels)
        ax[2].set_ylabel("validation macro-F1 (5 seeds)")
        ax[2].set_title("final training length")
        ax[2].legend(frameon=False, fontsize=5.5, loc="lower center")
        lo_ = ax[2].get_ylim()
        ax[2].set_ylim(lo_[0] - 0.006, lo_[1])
    for i, a_ in enumerate(ax):
        label(a_, "abc"[i])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_checks.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def collect_validation():
    V = {}
    for p in glob.glob(os.path.join(RESULTS, "validation", "*.json")):
        V[os.path.basename(p)[:-5]] = json.load(open(p))
    S["val"] = V
    for p in glob.glob(os.path.join(RESULTS, "final", "*.json")):
        d = json.load(open(p))
        for r in d.get("rows", []):
            for k in [k for k in r if "curve" in k]:
                r.pop(k)
        S.setdefault("final", {})[os.path.basename(p)[:-5]] = d
    if "patience" in V:
        rows = V["patience"]["rows"]
        g = lambda r: r["f1_p50"] - r["f1_p10"]
        b10 = max(rows, key=lambda r: r["f1_p10"])
        b50 = max(rows, key=lambda r: r["f1_p50"])
        second50 = sorted(rows, key=lambda r: -r["f1_p50"])[1]
        S["patience_analysis"] = dict(
            best_p10=dict(act=b10["act"], B=b10["B"], f1=b10["f1_p10"]),
            best_p50=dict(act=b50["act"], B=b50["B"], f1=b50["f1_p50"]),
            second_p50=dict(act=second50["act"], B=second50["B"], f1=second50["f1_p50"]),
            gain_smallB=float(np.mean([g(r) for r in rows if r["B"] <= 45])),
            gain_largeB=float(np.mean([g(r) for r in rows if r["B"] >= 512])),
            gain_by_act={a: float(np.mean([g(r) for r in rows if r["act"] == a])) for a in ACTS},
            n_zero_gain_relu_tanh_B_le_91=int(sum(g(r) == 0 for r in rows if r["act"] != "sigmoid" and r["B"] <= 91)),
            n_relu_tanh_B_le_91=int(sum(1 for r in rows if r["act"] != "sigmoid" and r["B"] <= 91)))
    S["data"] = J("data/stats.json")
    S["protocol"] = PROTOCOL
    # live-vs-table: same config & seed, different GPU / process
    pid = protocol_id(PROTOCOL)
    tab = {}
    for p in glob.glob(os.path.join(RESULTS, "evals", "table_*.jsonl")):
        for r in read_jsonl(p):
            if r.get("pid") == pid and r["seed"] == 0:
                tab[(r["act"], r["B"])] = (r["f1"], r["gpu"])
    diffs = []
    for p in glob.glob(os.path.join(RESULTS, "evals", "live_*.jsonl")):
        for r in read_jsonl(p):
            if (r["act"], r["B"]) in tab:
                diffs.append((abs(r["f1"] - tab[(r["act"], r["B"])][0]), r["gpu"], tab[(r["act"], r["B"])][1]))
    S["live_vs_table"] = dict(n=len(diffs), n_identical=int(sum(d[0] == 0 for d in diffs)),
                              max_abs_diff=float(max([d[0] for d in diffs], default=0)),
                              n_cross_gpu=int(sum(d[1] != d[2] for d in diffs)),
                              n_cross_gpu_identical=int(sum(d[1] != d[2] and d[0] == 0 for d in diffs)))


def make_texts():
    if "bo" in S:
        pr = S["bo"]["probes"]
        seen, parts, k = set(), [], 0
        first_rep = None
        for i, (a, B, f) in enumerate(pr, 1):
            if (a, B) in seen and first_rep is None and all((x[0], x[1]) in seen for x in pr[i - 1:]):
                first_rep = i
                break
            parts.append(f"{i}: {a} {B} {f:.4f}" + (" (repeat)" if (a, B) in seen else ""))
            seen.add((a, B))
        txt = "; ".join(parts)
        if first_rep:
            a, B, f = pr[first_rep - 1]
            txt += f"; probes {first_rep}–{len(pr)} all repeat earlier configurations (mostly {pr[-1][0]} {pr[-1][1]} {pr[-1][2]:.4f})"
        S["bo_progress_text"] = txt
        ls = S["bo"]["length_scale"] or []
        S["bo_ls_text"] = ", ".join(f"{x:.3g}" for x in ls)
    if "lrscale" in S.get("val", {}):
        l = S["val"]["lrscale"]["f1_by_act_B"]
        rows = []
        for a in ACTS:
            v = [l[a][k] for k in l[a]]
            rows.append(f"{a} {l[a]['16']:.4f} at B = 16, {l[a]['1024']:.4f} at B = 1024, range {min(v):.4f}–{max(v):.4f}")
        S["lrscale_text"] = "with lr $\\propto$ B the F1 is " + "; ".join(rows) + "."
    rules = {k: v for k, v in S.get("final", {}).items() if k.startswith("rule_")}
    if rules:
        t = []
        for k, r in sorted(rules.items()):
            t.append(f"for {r['act']}, B = {r['B']}: early stopping {r['val_f1_early_stopping_mean']:.4f} ± "
                     f"{r['val_f1_early_stopping_sd']:.4f}, same steps {r['val_f1_same_steps_mean']:.4f} ± "
                     f"{r['val_f1_same_steps_sd']:.4f}, same epochs {r['val_f1_same_epochs_mean']:.4f} ± "
                     f"{r['val_f1_same_epochs_sd']:.4f}")
        S["rule_text"] = "; ".join(t) + "."
    if "ga" in S and "bo" in S:
        g, b = S["ga"], S["bo"]
        d = abs(g["best_mean3"] - b["best_mean3"])
        sd = S["noise_sd_median"]
        same = (g["best"]["act"] == b["best"]["act"])
        t = (f"{'Both chose the same activation' if same else 'They chose different activations'} and batch sizes "
             f"{'next to each other' if abs(g['best']['B'] - b['best']['B']) <= 3 else 'that differ'}. On the "
             f"{S['n_seeds']}-seed mean landscape the two picks score {g['best_mean3']:.4f} (GA) and {b['best_mean3']:.4f} "
             + (f"(BO), a difference of {d:.5f}, " if d >= 5e-5 else "(BO), a difference below 0.0001, ") + f"{'much smaller' if d < sd / 2 else ('smaller' if d < sd else 'larger')} than the seed SD of {sd:.4f}. ")
        fg, fb = S.get("final", {}).get("final_ga"), S.get("final", {}).get("final_bo")
        if fg and fb:
            t += (f"The test F1 of the final models is {fg['test_f1_mean']:.4f} ± {fg['test_f1_sd']:.4f} (GA) and "
                  f"{fb['test_f1_mean']:.4f} ± {fb['test_f1_sd']:.4f} (BO); without the {fg['n_test_overlap']} test images "
                  f"that also occur in the training pool, {np.mean([r['test_f1_without_overlap'] for r in fg['rows']]):.4f} and "
                  f"{np.mean([r['test_f1_without_overlap'] for r in fb['rows']]):.4f}. ")
        t += ("So I think the two methods found essentially the same answer, and my guess is that the remaining difference is mostly noise. Cost was "
              f"different: the GA trained {g['n_unique_trained']} distinct configurations in {g['wall_total_min']:.0f} min, the BO "
              f"{b['n_unique']} in {b['wall_total_min']:.0f} min (same GPU).")
        S["compare_text"] = t
    if "replay" in S:
        m = S["replay"]["methods"]
        def row(k, short):
            r = m[k]
            return (f"{short}: mean score {r['ind_mean']:.4f}, median percentile {r['ind_pct_median']:.1%} of all 3027, "
                    f"{r['n_unique_mean']:.0f} distinct trainings, ReLU in {r['act_freq']['relu']:.0%} of runs")
        keys = [("GA (default: age + 1 elite)", "GA (mine)"), ("GA pure age-based", "pure age-based GA"),
                ("BO (mine: log2 B, ARD, UCB)", "BO (mine)"), ("BO package default", "BO with package defaults"),
                ("random search (40)", "random search with 40"), ("random search (80)", "random search with 80")]
        S["replay_text"] = "Results over 100 runs each: " + "; ".join(row(k, sh) for k, sh in keys if k in m) + "."
    ab = S.get("val", {}).get("ga_ablation", {}).get("results", {})
    for f, res in ab.items():
        for k in list(res):
            if k.startswith("random search"):
                res["random search"] = res[k]


def main():
    os.makedirs(FIG, exist_ok=True)
    A, gpus = load_compact()
    S["table_gpus"] = gpus
    S["n_table_runs"] = int(sum(gpus.values()))
    mean3, sd3 = fig_landscape(A)
    import traceback
    for name, fn in [("ga", lambda: fig_ga(mean3)), ("bo", lambda: fig_bo(mean3)), ("val", fig_validation), ("compare", fig_compare),
                     ("checks", lambda: fig_checks(A)), ("collect", collect_validation)]:
        try:
            fn()
        except Exception:
            print(f"[plot] {name} failed:")
            traceback.print_exc()
    try:
        make_texts()
    except Exception:
        import traceback
        traceback.print_exc()
    save_json(os.path.join(RESULTS, "summary.json"), S)
    print("wrote figures and results/summary.json")
    for k in ("table_n_done_per_seed", "noise_sd_median", "landscape_best_mean3", "landscape_best_seed0",
              "n_within_noise_of_best", "within_noise_by_act", "ga", "bo", "live_vs_table"):
        if k in S:
            print(k, S[k])


if __name__ == "__main__":
    main()
