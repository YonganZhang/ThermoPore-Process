"""Diagnostic controls sharing the structure-only probes with the neural model."""

import numpy as np
from lightgbm import LGBMRegressor

from arch_arrays import get
from arch_data import OUT, membership
from q3data import C3, write
from q3metrics import CH, columns, metrics, partition


def main():
    _meta, pop, folds = membership()
    for task in (C3, CH, "independent", "mix"):
        ids, (x, n, e, prior, y) = get(task, pop)
        idx = {c: i for i, c in enumerate(ids)}
        splits = (
            [partition(folds[task], f) for f in range(5)]
            if task in (C3, CH)
            else [(pop["independent"], [], pop["test"])]
        )
        nv = (n[:, :, 0] != 0).sum(1, keepdims=True).clip(min=1)
        x = np.c_[x, prior, n.sum(1) / nv, (e @ n).sum(1) / nv]
        width = 6 if task == "mix" else len(columns(task))
        yh = []
        yt = []
        names = []
        analytic = []
        for fold, split in enumerate(splits):
            tr, _, ev = [np.array([idx[c] for c in s]) for s in split]
            result = []
            for j in range(width):
                keep = tr[np.isfinite(y[tr, j])]
                model = LGBMRegressor(
                    random_state=1,
                    n_estimators=300,
                    num_leaves=20,
                    learning_rate=0.04,
                    n_jobs=4,
                    verbosity=-1,
                )
                model.fit(x[keep], y[keep, j])
                result.append(model.booster_.predict(x[ev], num_threads=4))
                if task not in (C3, CH):
                    print(task, j)
            z = np.stack(result, 1)
            t = y[ev, :width]
            if task == C3:
                z = np.exp(z)
                t = np.exp(t)
                u = prior[:, 0] - prior[:, 1]
                calibrated = np.polyval(np.polyfit(u[tr], np.exp(y[tr, 0]), 2), u[ev])
                analytic.append(np.c_[np.exp(u[ev]), calibrated])
            yh.append(z)
            yt.append(t)
            names += split[2]
        z = np.vstack(yh)
        t = np.vstack(yt)
        np.savez(OUT / (task + "_matched.npz"), ids=names, y=t, pred=z)
        score = []
        for yhat, true in zip(z.T, t.T):
            m = np.isfinite(true)
            score.append(metrics(true[m], yhat[m]))
        print(task, score)
        write(OUT / (task + "_matched.json"), score)
        if analytic:
            z = np.vstack(analytic)
            np.savez(OUT / "analytic.npz", ids=names, y=t, pred=z)
            write(OUT / "analytic.json", [metrics(t[:, 0], v) for v in z.T])


if __name__ == "__main__":
    main()
