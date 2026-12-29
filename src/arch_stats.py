"""Paired, stratified family bootstrap. Each seed reuses the same families."""

import sys

import numpy as np
from scipy.stats import wilcoxon

from arch_data import OUT
from arch_eval import KEYS, SEEDS, TASKS, score
from harness import emit
from q3data import write


def draws(fam, fold, reps, seed=4417):
    rng = np.random.default_rng(seed)
    names, inv = np.unique(fam, return_inverse=True)
    wt = np.zeros((reps, len(names)), dtype="i")
    for f in np.unique(fold):
        idx = np.unique(inv[fold == f])
        assert np.isin(inv, idx).sum() == (fold == f).sum()
        wt[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=reps)
    return wt[:, inv], inv


def weighted(y, z, w):
    # Exact metrics under integer multiplicities, including quantile ties.
    assert np.isfinite(y + z).all()
    err = abs(z - y)
    n = w.sum(1)
    sst = w @ (y * y) - (w @ y) ** 2 / n
    order = np.argsort(-err)
    e = err[order]
    c = w[:, order].cumsum(1)
    k = np.minimum(5, c)
    top5 = k[:, 0] * e[0] ** 2 + np.diff(k, axis=1) @ (e[1:] ** 2)
    j = n - np.ceil(0.95 * (n - 1)).astype(int)
    cutoff = e[(c >= j[:, None]).argmax(1)]
    tail = w * (err[None, :] >= cutoff[:, None])
    return np.stack(
        [w @ err / n, 1 - (w @ (err**2)) / sst, top5, np.sqrt((tail @ (err**2)) / tail.sum(1))], 1
    )


def resample(y, z, w):
    rows = []
    for t, p in zip(y.T, z.T, strict=True):
        valid = np.isfinite(t)
        rows.append(
            np.vstack(
                [
                    weighted(t[valid], p[valid], block[:, valid].astype(float))
                    for block in np.array_split(w, 1 + len(w) // 200)
                ]
            )
        )
    return np.mean(rows, 0)


def paired_p(values):
    if not np.any(values):
        return 1.0
    return float(wilcoxon(values, alternative="two-sided", method="auto").pvalue)


def main(directory, reps=2000):
    results = []
    for task, groups in TASKS.items():
        data = np.load(directory / (task + "_joined.npz"))
        y = data["y"]
        a = data["pred"]
        fold = data["fold"]
        w, fam = draws(data["family"], fold, reps)
        for gas, js in groups.items():
            t = y[:, js]
            z = a[:, js]
            ours = score(t, z)
            boot = resample(t, z, w)
            np.testing.assert_allclose(
                resample(t, z, np.ones((1, len(t))))[0], ours, rtol=1.0e-7, atol=1.0e-8
            )
            for key in data.files:
                if key in ("ids", "fold", "family", "y", "pred", "seeds"):
                    continue
                b = data[key][:, js]
                seeds = data["seeds"]
                candidate = "full"
                comparison = ours
                replicate = boot
                estimated = z
                if key.startswith(("spb_single_", "spb_multi_", "pore_")):
                    seed = int(key.rsplit("_", 1)[1])
                    seeds = seeds[[SEEDS.index(seed)]]
                    candidate = f"full_{seed}"
                    estimated = seeds[0][:, js]
                    comparison = score(t, estimated)
                    replicate = resample(t, estimated, w)
                sign = np.array([1, -1, 1, 1])
                gain = (score(t, b) - comparison) * sign
                paired = (resample(t, b, w) - replicate) * sign
                abs_diff = np.nanmean(np.abs(b - t) - np.abs(estimated - t), axis=1)
                per_family = np.bincount(fam, weights=abs_diff) / np.bincount(fam)
                seed_gains = [(score(t, b) - score(t, s[:, js])) * sign for s in seeds]
                fold_p = [None] * 4
                if len(set(fold)) > 1:
                    # Average paired differences over seeds before the fold test.
                    by_fold = []
                    for f in sorted(set(fold)):
                        take = fold == f
                        v = score(t[take], b[take])
                        by_fold.append(
                            np.mean([(v - score(t[take], s[take][:, js])) * sign for s in seeds], 0)
                        )
                    fold_p = [paired_p(v) for v in np.array(by_fold).T]
                for j, metric in enumerate(KEYS):
                    ci = np.quantile(paired[:, j], [0.025, 0.975])
                    results.append(
                        {
                            "task": task,
                            "gas": gas,
                            "baseline": key,
                            "candidate": candidate,
                            "seed_count": len(seeds),
                            "metric": metric,
                            "gain": float(gain[j]),
                            "ci_low": float(ci[0]),
                            "ci_high": float(ci[1]),
                            "reps": reps,
                            "families": len(per_family),
                            "seed_wins": int((np.array(seed_gains)[:, j] > 0).sum()),
                            "fold_wilcoxon_two_sided": fold_p[j],
                            "family_mae_wilcoxon_two_sided": paired_p(per_family) if j == 0 else None,
                        }
                    )
                print(task, gas, key, "95% lower", np.quantile(paired, 0.025, axis=0))
    emit(directory / "uncertainty.csv", results)
    write(directory / "uncertainty.json", results)


if __name__ == "__main__":
    main(OUT / sys.argv[1])
