"""Genetic Algorithm written from scratch (numpy only): roulette-wheel parent selection, one-point crossover,
per-locus mutation, age-based survivor selection (every individual lives exactly `lifespan` generations).

Chromosome (default, act_code="ternary") = 11 loci:  [A | g9 ... g0]
  * A in {0, 1, 2}: activation locus (relu, sigmoid, tanh). Mutation replaces it by one of the OTHER two values
    uniformly, so the mutation chain is symmetric and has the uniform distribution as its stationary law.
  * g9..g0: batch-size gene, 10 bits, Gray-coded integer v in 0..1023 -> B = round(16 * 64 ** (v / 1023)), a log
    scale from exactly 16 (v = 0) to exactly 1024 (v = 1023). Every 10-bit pattern is valid. Gray code makes
    neighbouring v values differ in one bit, so one mutation can move B by one step.
  One-point crossover cuts between two loci (cut in 1..10), so the activation is inherited as one unit.
Ablation (act_code="bits2"): the activation is two bits, 00 relu / 01 sigmoid / 10 tanh / 11 invalid, and an
  invalid child is repaired by redrawing a valid code uniformly. This was my first version; the flat-landscape test
  (automl/validate.py ga_flat) showed it drifts towards relu (00 is the bit-wise "neighbour" of both other codes,
  and crossover of 01 x 10 at the middle cut creates 00 and 11), so the default is the ternary locus.
Age-based selection: population N, lifespan L. In each generation every individual gets one year older,
the N / L oldest die (FIFO; ties are impossible because the initial population gets staggered ages
0..L-1), and N / L children replace them. Survival does not depend on fitness; selection pressure comes
only from the roulette wheel used to pick parents. Default: ONE elite, i.e. the current best individual is exempt
from dying of old age (the next-oldest dies instead). Without it, the handout's rule "pick the best vector of the
LAST generation" often throws away the best configuration found so far (it simply aged out); the ablation in
automl/validate.py (ga_ablation) shows pure age-based replacement then loses to random search. `elitism=False`
gives pure age-based replacement (ablation and second live run).
Roulette: P(i) = w_i / sum(w). `scaling="window"` (default) uses w_i = f_i - min f + eps * (max f - min f),
because F1 values are all near 0.95 and raw F1 gives almost uniform selection. `scaling="raw"` uses w_i = f_i.
If all weights are 0 or all fitnesses are equal, selection is uniform. Non-finite fitness is set to the minimum.
"""
import numpy as np

from automl.common import ACTS, B_MAX, B_MIN

N_ACT_BITS, N_B_BITS = 2, 10
L_BITS = N_ACT_BITS + N_B_BITS  # length of the bits2 chromosome; the ternary chromosome has 1 + N_B_BITS loci


# --------------------------------------------------------------- encoding ----
def gray_encode(v):
    return v ^ (v >> 1)


def gray_decode(g):
    v = 0
    while g:
        v ^= g
        g >>= 1
    return v


def bits_to_int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def int_to_bits(v, n):
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def v_to_B(v):
    return int(min(B_MAX, max(B_MIN, round(B_MIN * (B_MAX / B_MIN) ** (v / (2 ** N_B_BITS - 1))))))


def B_to_v(B):
    """Closest code to a batch size (inverse of v_to_B up to rounding)."""
    v = np.log(B / B_MIN) / np.log(B_MAX / B_MIN) * (2 ** N_B_BITS - 1)
    return int(min(2 ** N_B_BITS - 1, max(0, round(v))))


def n_act_loci(code):
    return 1 if code == "ternary" else N_ACT_BITS


def genome_v(genes, code="ternary"):
    return gray_decode(bits_to_int(genes[n_act_loci(code):]))


def decode(genes, code="ternary"):
    if code == "ternary":
        a = int(genes[0])
    else:
        a = bits_to_int(genes[:N_ACT_BITS])
    if not 0 <= a < len(ACTS):
        raise ValueError("invalid activation code (should have been repaired)")
    return v_to_B(genome_v(genes, code)), ACTS[a]


def encode(B, act, code="ternary"):
    a = [ACTS.index(act)] if code == "ternary" else int_to_bits(ACTS.index(act), N_ACT_BITS)
    return a + int_to_bits(gray_encode(B_to_v(B)), N_B_BITS)


def random_genome(rng, code="ternary"):
    a = [int(rng.integers(len(ACTS)))] if code == "ternary" else rng.integers(0, 2, N_ACT_BITS).tolist()
    return a + rng.integers(0, 2, N_B_BITS).tolist()


def repair(genes, rng, code="bits2"):
    """bits2 only: invalid activation code 11 -> redraw uniformly among the valid codes. Returns (genes, repaired?)."""
    if code == "ternary":
        return list(genes), False
    a = bits_to_int(genes[:N_ACT_BITS])
    if a < len(ACTS):
        return list(genes), False
    return int_to_bits(int(rng.integers(len(ACTS))), N_ACT_BITS) + list(genes[N_ACT_BITS:]), True


# -------------------------------------------------------------- operators ----
def roulette_weights(f, scaling="window", eps=0.1):
    f = np.asarray(f, dtype=float)
    if not np.all(np.isfinite(f)):
        f = np.where(np.isfinite(f), f, np.nanmin(np.where(np.isfinite(f), f, np.inf)) if np.any(np.isfinite(f)) else 0)
    if scaling == "raw":
        w = np.clip(f, 0, None)
    elif scaling == "uniform":  # control: no fitness-based parent selection at all
        w = np.ones_like(f)
    elif scaling == "window":
        rng_f = f.max() - f.min()
        w = f - f.min() + eps * rng_f
    else:
        raise ValueError(scaling)
    if w.sum() <= 0 or f.max() == f.min():
        w = np.ones_like(f)
    return w / w.sum()


def roulette(p, rng, k=1):
    """Spin the wheel k times (with replacement): cumulative sum + uniform draw."""
    c = np.cumsum(p)
    c[-1] = 1.0  # guard against round-off so u < 1 always lands on an index
    return [int(np.searchsorted(c, rng.random(), side="right")) for _ in range(k)]


def one_point_crossover(p1, p2, rng):
    c = int(rng.integers(1, len(p1)))  # cut between locus c-1 and c, c in 1..len-1 (never a plain copy)
    return p1[:c] + p2[c:], p2[:c] + p1[c:], c


def mutate(genes, pm, rng, code="ternary"):
    """Each locus mutates with probability pm. Bits flip; the ternary activation locus moves to one of the
    other two values uniformly."""
    out, n = list(genes), 0
    for k in range(len(out)):
        if rng.random() < pm:
            n += 1
            if code == "ternary" and k == 0:
                out[0] = (out[0] + int(rng.integers(1, len(ACTS)))) % len(ACTS)
            else:
                out[k] ^= 1
    return out, n


# -------------------------------------------------------------------- GA ----
def run_ga(fitness, seed=0, pop_size=12, lifespan=3, generations=30, pc=0.9, pm=1.0 / 11,
           scaling="window", eps=0.1, elitism=True, init=None, callback=None, act_code="ternary"):
    """fitness(B, act) -> float. Returns a dict with the per-generation history.

    Generation 0 = the random initial population. Each later generation creates pop_size / lifespan children.
    """
    assert pop_size % lifespan == 0, "pop_size must be a multiple of lifespan"
    n_child = pop_size // lifespan
    rng = np.random.default_rng(seed)
    next_id = [0]
    n_repaired = [0]

    def new_ind(bits, gen, parents=(), cut=None):
        bits, rep = repair(list(bits), rng, act_code)
        n_repaired[0] += int(rep)
        B, act = decode(bits, act_code)
        ind = dict(id=next_id[0], bits=bits, B=B, act=act, v=genome_v(bits, act_code), age=0, born=gen,
                   parents=list(parents), cut=cut, fitness=float(fitness(B, act)))
        next_id[0] += 1
        return ind

    if init is None:
        pop = [new_ind(random_genome(rng, act_code), 0) for _ in range(pop_size)]
    else:
        pop = [new_ind(encode(B, a, act_code), 0) for B, a in init]
    ages = np.repeat(np.arange(lifespan), n_child)
    rng.shuffle(ages)
    for ind, a in zip(pop, ages):
        ind["age"] = int(a)

    hist = []

    def snapshot(gen, extra=None):
        f = np.array([i["fitness"] for i in pop])
        rec = dict(gen=gen, mean=float(f.mean()), max=float(f.max()), min=float(f.min()),
                   n_unique_geno=len({tuple(i["bits"]) for i in pop}),
                   n_unique_pheno=len({(i["B"], i["act"]) for i in pop}),
                   pop=[{k: i[k] for k in ("id", "B", "act", "v", "age", "born", "fitness", "parents", "cut")}
                        for i in pop])
        if extra:
            rec.update(extra)
        hist.append(rec)
        if callback:
            callback(rec)

    snapshot(0)
    for gen in range(1, generations + 1):
        f = np.array([i["fitness"] for i in pop])
        p = roulette_weights(f, scaling, eps)
        children, picks = [], []
        while len(children) < n_child:
            i1, i2 = roulette(p, rng, 2)
            picks += [i1, i2]
            a, b = pop[i1]["bits"], pop[i2]["bits"]
            if rng.random() < pc:
                c1, c2, cut = one_point_crossover(a, b, rng)
            else:
                c1, c2, cut = list(a), list(b), None
            for c in (c1, c2):
                if len(children) < n_child:
                    c, _ = mutate(c, pm, rng, act_code)
                    children.append(new_ind(c, gen, (pop[i1]["id"], pop[i2]["id"]), cut))
        sel_p = {pop[k]["id"]: float(p[k]) for k in range(len(pop))}
        # age-based survivor selection
        for ind in pop:
            ind["age"] += 1
        order = sorted(range(len(pop)), key=lambda k: (-pop[k]["age"], rng.random()))
        die = set(order[:n_child])
        if elitism:
            best = max(range(len(pop)), key=lambda k: pop[k]["fitness"])
            if best in die:
                die.remove(best)
                die.add(order[n_child])  # the next oldest dies instead
        dead_ids = [pop[k]["id"] for k in sorted(die)]
        pop = [pop[k] for k in range(len(pop)) if k not in die] + children
        snapshot(gen, dict(picks=[hist[-1]["pop"][k]["id"] for k in picks], sel_p=sel_p, dead=dead_ids))
    best = max(pop, key=lambda i: (i["fitness"], -i["id"]))
    return dict(history=hist, best=dict(B=best["B"], act=best["act"], fitness=best["fitness"], id=best["id"]),
                n_repaired=n_repaired[0], n_individuals=next_id[0])
