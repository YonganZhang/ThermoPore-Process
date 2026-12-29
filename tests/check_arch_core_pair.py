"""Independent CPU audit from the delivered CSVs using literal family replication."""

import csv
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

BASE = Path(os.environ["ARCH"]) / "core_paired_seed1"
MODELS = ["spb_multi", "geo", "phys_seed1", "phys_ensemble"]
KEYS = ["mae", "r2", "top5_sse", "p95_rmse"]
SIGN = np.array([1, -1, 1, 1])


def read(name, base=BASE):
    with (base / name).open(newline="") as f:
        return list(csv.DictReader(f))


def components(a):
    y = a[:, 0]
    e = abs(a[:, 1:] - y[:, None])
    q = np.percentile(e, 95, axis=0)
    tails = e >= q
    return np.stack(
        [
            e.mean(0),
            1 - (e**2).sum(0) / ((y - y.mean()) ** 2).sum(),
            (np.sort(e, axis=0)[-5:] ** 2).sum(0),
            np.sqrt(((e**2) * tails).sum(0) / tails.sum(0)),
        ],
        axis=1,
    )


def repeated(rows, models=MODELS):
    # One draw table per task. Each family belongs to exactly one validation fold.
    owner = {}
    for r in rows:
        assert owner.setdefault(r["family"], r["fold"]) == r["fold"]
    index = {}
    rng = np.random.default_rng(4417)
    for f in sorted(set(owner.values())):
        groups = sorted(s for s in owner if owner[s] == f)
        n = len(groups)
        counts = rng.multinomial(n, [1 / n] * n, size=2000)
        index.update(zip(groups, counts.T, strict=True))
    scores = []
    for name in sorted({r["target"] for r in rows}):
        data = [r for r in rows if r["target"] == name and r["truth"] != ""]
        values = np.array([[r[m] for m in ["truth", *models]] for r in data], dtype=float)
        weights = np.array([index[r["family"]] for r in data]).T
        by_fold = np.array([r["fold"] for r in data])
        result = [components(values)]
        result.extend(components(values[by_fold == f]) for f in sorted(set(by_fold)))
        result.extend(components(np.repeat(values, count, axis=0)) for count in weights)
        scores.append(result)
    return np.mean(scores, axis=0)


def verify(base=BASE, models=MODELS, pair_file="paired_48.csv", expected=48):
    aligned = read("aligned.csv", base)
    comparisons = read(pair_file, base)
    assert len({(r["task"], r["sample_id"], r["target"]) for r in aligned}) == len(aligned) == 19298
    assert len({(r["gas"], r["metric"], r["baseline"], r["candidate"]) for r in comparisons}) == expected
    count = 0
    for gas, prefix in [("C3", "S_"), ("CH4", "CH4_"), ("N2", "N2_")]:
        rows = [r for r in aligned if r["target"].startswith(prefix)]
        scores = repeated(rows, models)
        for row in comparisons:
            if row["gas"] != gas:
                continue
            k = KEYS.index(row["metric"])
            ref, candidate = [scores[:, models.index(row[m]), k] for m in ("baseline", "candidate")]
            gain = (ref - candidate) * SIGN[k]
            ci = np.percentile(gain[6:], [2.5, 97.5])
            signed = wilcoxon(gain[1:6], alternative="two-sided", method="exact")
            np.testing.assert_allclose(
                [ref[0], candidate[0], gain[0], *ci, signed.statistic, signed.pvalue, (gain[1:6] > 0).sum()],
                [
                    float(row[k])
                    for k in (
                        "reference_score",
                        "candidate_score",
                        "gain",
                        "ci_low",
                        "ci_high",
                        "W",
                        "p_two_sided",
                        "fold_wins",
                    )
                ],
                rtol=1e-10,
                atol=1e-12,
            )
            count += 1
        print(gas, len(rows), "predictions checked")
    assert count == expected
    print(f"{count} exact tests + {2 * count} confidence limits checked")


if __name__ == "__main__":
    verify()
