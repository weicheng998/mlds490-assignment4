"""Ground-truth landscape: train every (activation, B) with B = 16..1024 (3 x 1009 = 3027 configs) for several
seeds. Sharded and resumable: jobs already present in any results/evals/table_*.jsonl are skipped.
Jobs are ordered seed-major, so seed 0 (the seed the GA/BO black box uses) finishes first.

usage: CUDA_VISIBLE_DEVICES=0 python -m automl.sweep --seeds 0,1,2 --shard 3 --nshard 12 --name d1g0
       python -m automl.sweep --grid coarse ...   (log-spaced subset, for quick checks)
"""
import argparse
import glob
import os
import socket

import numpy as np

from automl.common import ACTS, B_MAX, B_MIN, RESULTS, device_name, get_device, read_jsonl, set_deterministic
from automl.train import PROTOCOL, Evaluator, load_data_on, protocol_id

EVALS = os.path.join(RESULTS, "evals")


def coarse_Bs(n=25):
    return sorted({int(round(b)) for b in np.geomspace(B_MIN, B_MAX, n)})


def job_list(seeds, grid="full"):
    Bs = list(range(B_MIN, B_MAX + 1)) if grid == "full" else coarse_Bs()
    jobs = []
    for s in seeds:
        rng = np.random.default_rng(1000 + s)
        js = [(a, B, s) for B in Bs for a in ACTS]
        rng.shuffle(js)  # balance cheap/expensive configs across shards
        jobs += js
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--grid", default="full", choices=["full", "coarse"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--name", default=None)
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args()
    set_deterministic()
    dev = get_device(a.allow_cpu)
    data, info = load_data_on(dev)
    name = a.name or f"{socket.gethostname().split('.')[0]}_{a.shard}"
    others = [p for p in glob.glob(os.path.join(EVALS, "table_*.jsonl"))]
    ev = Evaluator(data, os.path.join(EVALS, f"table_{name}.jsonl"), read_paths=others,
                   dev_name=device_name(dev), tag="table")
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = job_list(seeds, a.grid)[a.shard::a.nshard]
    todo = [j for j in jobs if j not in ev.cache]
    print(f"[sweep {name}] pid {protocol_id(PROTOCOL)} {info} gpu={device_name(dev)} jobs={len(jobs)} todo={len(todo)}",
          flush=True)
    for k, (act, B, s) in enumerate(todo):
        f1 = ev(B, act, s)
        r = ev.record(B, act, s)
        if k % 20 == 0:
            print(f"  {k}/{len(todo)} {act} B={B} seed={s} f1={f1:.4f} ep={r['epochs']} wall={r['wall']:.1f}s",
                  flush=True)
    print(f"[sweep {name}] done", flush=True)


if __name__ == "__main__":
    main()
