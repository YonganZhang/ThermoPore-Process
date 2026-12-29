"""Replicate registered hMOF LightGBM, and a separate Xe/Kr comparison."""

import numpy as np
from lightgbm import LGBMRegressor

from arch_data import OUT, membership
from q3data import graphs, labels
from q3metrics import COLS, metrics

MIX = [f"{gas}_q_{p}" for gas in ("Xe", "Kr") for p in [1, 5, 10]]


def main():
    _meta, pop, _folds = membership()
    data = labels()
    ids = pop["independent"] + pop["test"]
    t = np.array([[data[c].get(k, np.nan) for k in COLS[:14] + MIX] for c in ids], np.float32)
    d = {}
    for shard in graphs("full"):
        d.update({k: v[-1] for k, v in shard.items()})
    x = np.stack([d[c] for c in ids])
    tr = len(pop["independent"])
    res = []
    for j, k in enumerate(COLS[:14] + MIX):
        y = t[:tr, j]
        keep = np.isfinite(y)
        model = LGBMRegressor(
            random_state=1, n_estimators=300, num_leaves=20, learning_rate=0.04, n_jobs=3, verbosity=-1
        )
        model.fit(x[:tr][keep], y[keep])
        z = model.booster_.predict(x[tr:], num_threads=3)
        valid = np.isfinite(t[tr:, j])
        print(k, metrics(t[tr:, j][valid], z[valid]))
        res.append(z)
    for name, sl in [("independent", slice(0, 14)), ("mix", slice(14, None))]:
        np.savez(OUT / (name + "_tree.npz"), ids=ids[tr:], pred=np.stack(res, 1)[:, sl], y=t[tr:, sl])


if __name__ == "__main__":
    main()
