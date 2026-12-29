"""Pair identical C3 pilot recipes across seeds, folds and resampled families."""

import argparse

import numpy as np

from arch_data import OUT, membership
from arch_eval import C3, KEYS, SEEDS, paired, score
from arch_stats import draws, paired_p, resample
from harness import emit
from q3data import write
from q3metrics import targets

SIGN = np.array([1, -1, 1, 1])


def compute(y, candidate, reference, w, family, fold):
    """Aggregate seed differences first. Resampling uses the same families for all seeds."""
    assert candidate.shape == reference.shape == (len(candidate), len(y), 1)
    pairs = list(zip(candidate, reference, strict=True))

    def delta(c, b, i):
        return (score(y[i], b[i]) - score(y[i], c[i])) * SIGN

    all_rows = np.ones(len(y), dtype=bool)
    gains = np.stack([delta(c, b, all_rows) for c, b in pairs])
    foldwise = np.stack([[delta(c, b, fold == f) for f in range(5)] for c, b in pairs])
    boot = np.mean([(resample(y, b, w) - resample(y, c, w)) * SIGN for c, b in pairs], axis=0)
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    adiff = (np.abs(reference - y) - np.abs(candidate - y)).mean(0)[:, 0]
    family_diff = np.bincount(family, weights=adiff) / np.bincount(family)
    rows = []
    for k, key in enumerate(KEYS):
        rows.append(
            {
                "metric": key,
                "seed_mean_gain": gains[:, k].mean(),
                "ci_low": ci[0, k],
                "ci_high": ci[1, k],
                "seed_wins": int((gains[:, k] > 0).sum()),
                "fold_wins": int((foldwise[:, :, k].mean(0) > 0).sum()),
                "fold_wilcoxon_p": paired_p(foldwise[:, :, k].mean(0)),
                "seed_wilcoxon_p": paired_p(gains[:, k]) if len(gains) > 1 else None,
                "family_mae_p": paired_p(family_diff) if k == 0 else None,
            }
        )
    return rows, foldwise


def main(directory, seeds):
    d = OUT / directory
    assert len(seeds) == len(set(seeds)) and set(seeds) <= set(SEEDS)
    meta, pop, folds = membership()
    data = np.load(d / (C3 + "_joined.npz"))
    ids = list(data["ids"])
    assert ids == pop[C3]
    t = targets(C3, ids)
    y = data["y"]
    np.testing.assert_allclose(np.exp([[t[c][0]] for c in ids]), y, rtol=1.0e-6)
    fold = data["fold"]
    assert all(list(data["ids"][fold == f]) == part for f, part in enumerate(folds[C3]))
    assert list(data["family"]) == [meta[c]["group"] for c in ids]
    w, family = draws(data["family"], fold, 2000)
    candidate = data["seeds"][[SEEDS.index(s) for s in seeds]]
    rows = []
    metrics = []
    checks = []
    for kind in ["spb_multi", "spb_single"]:
        ref = np.stack([paired(OUT / f"spb{s}" / kind / "oof.npz", ids, y) for s in seeds])
        results, gains = compute(y, candidate, ref, w, family, fold)
        for j, s in enumerate(seeds):
            for f in range(5):
                checks.append(dict(reference=kind, seed=s, fold=f, **dict(zip(KEYS, gains[j, f]))))
            for model, v in [(kind, ref[j]), ("full", candidate[j])]:
                metrics.append(dict(reference=kind, model=model, seed=s, **dict(zip(KEYS, score(y, v)))))
        rows.extend([dict(reference=kind, seed_count=len(seeds), **m) for m in results])
    dest = OUT / (directory + "_c3_paired_" + "_".join(map(str, seeds)))
    dest.mkdir(exist_ok=True)
    emit(dest / "per_fold.csv", checks)
    emit(dest / "metrics.csv", metrics)
    emit(dest / "gains.csv", rows)
    write(
        dest / "spec.json",
        {
            "seeds": seeds,
            "rows": len(y),
            "families": int(family.max() + 1),
            "folds": 5,
            "reps": 2000,
            "recipe": directory,
            "estimand": "Mean paired per-seed OOF gains. Shared bootstrap weights within fold across seeds. Two-sided tests.",
        },
    )
    print(dest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    main(args.directory, args.seeds)
