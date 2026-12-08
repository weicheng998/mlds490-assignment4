"""Build train_X.npy, train_y.npy, test_X.npy, test_y.npy (digits 0-9 only) from the Assignment 3 data.

The handout names these four files but no separate files were posted; it says the data is the same as in A3.
A3: train_data.npy = 100 client dicts {'images': list of 28x28 float32, 'labels': list of int (0-61)},
    test_data.npy[0] = pooled test set. This assignment is not federated, so I pool all clients first,
    then keep labels 0-9 (the digit classes of FEMNIST; checked visually in results/data/digit_samples.png).
Nothing else is changed here (no de-duplication: that is a modelling choice made in automl/data.py).

usage: python scripts/build_data.py --a3 ../assignment_3/data --out data
"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--a3", default=os.path.expanduser("~/Projects/mlds/assignment_3/data"))
ap.add_argument("--out", default="data")
a = ap.parse_args()

tr = np.load(os.path.join(a.a3, "train_data.npy"), allow_pickle=True)
te = np.load(os.path.join(a.a3, "test_data.npy"), allow_pickle=True)
X = np.concatenate([np.asarray(c["images"], dtype=np.float32) for c in tr])
y = np.concatenate([np.asarray(c["labels"], dtype=np.int64) for c in tr])
cid = np.concatenate([np.full(len(c["labels"]), k) for k, c in enumerate(tr)])
Xt = np.asarray(te[0]["images"], dtype=np.float32)
yt = np.asarray(te[0]["labels"], dtype=np.int64)
m, mt = y < 10, yt < 10
os.makedirs(a.out, exist_ok=True)
np.save(os.path.join(a.out, "train_X.npy"), X[m])
np.save(os.path.join(a.out, "train_y.npy"), y[m])
np.save(os.path.join(a.out, "train_client.npy"), cid[m])  # only for the data report (not used in training)
np.save(os.path.join(a.out, "test_X.npy"), Xt[mt])
np.save(os.path.join(a.out, "test_y.npy"), yt[mt])
print(f"pooled train {len(y)} -> digits {m.sum()}; test {len(yt)} -> digits {mt.sum()}")
