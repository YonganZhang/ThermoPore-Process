"""Paired percentile intervals for physical-unit metrics with whole-family weights."""

from itertools import combinations

import numpy as np

from arch_eval import KEYS
from arch_stats import draws, weighted

SIGN = (1, -1, 1, 1)


def estimates(t, z, w):
    valid = np.isfinite(t)
    t, z = t[valid], z[valid]
    assert np.isfinite(z).all()
    result = np.full((len(w), 4), np.nan)
    if not len(t):
        return result
    for start in range(0, len(w), 100):
        ww = w[start : start + 100, :][:, valid].astype(float)
        good = ww.sum(1) > 0
        weight = ww[good]
        if not len(weight):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            block = weighted(t, z, weight)
        hi = np.where(weight > 0, t, -np.inf).max(1)
        lo = np.where(weight > 0, t, np.inf).min(1)
        block[hi == lo, 1] = np.nan
        assert np.isfinite(block[:, [0, 2, 3]]).all() and np.isfinite(block[hi != lo, 1]).all()
        result[start + np.flatnonzero(good)] = block
    return result


def interval(x):
    keep = x[1:][np.isfinite(x[1:])]
    lo, hi = np.percentile(keep, [2.5, 97.5]) if len(keep) else (None, None)
    return {"low": lo, "high": hi, "valid_draws": len(keep), "draws": len(x) - 1}


def finite(v):
    return float(v) if np.isfinite(v) else None


def score_panel(dataset, panel, keys, y, pred, family, fold, output, candidates):
    assert y.ndim == 2 and len(y) == len(family) == len(fold)
    assert all(z.shape == y.shape and np.isfinite(z).all() for z in pred.values())
    support = np.isfinite(y).any(1)
    if not support.any():
        return
    y = y[support]
    family, fold = family[support], fold[support]
    draws0, _ = draws(family, fold, 2000, seed=4417)
    w = np.vstack((np.ones(len(y), dtype=np.int32), draws0))
    vals = {
        m: np.stack([estimates(y[:, j], z[support, j], w) for j in range(len(keys))]) for m, z in pred.items()
    }
    for j, name in enumerate([*keys, "macro"]):
        take = np.isfinite(y[:, j]) if j < len(keys) else np.ones(len(y), bool)
        meta = {
            "dataset": dataset,
            "panel": panel,
            "target": name,
            "n_ids": int(take.sum()),
            "families": len(set(family[take])),
            "n_labels": int(take.sum() if j < len(keys) else np.isfinite(y).sum()),
        }
        numbers = {m: (v[j] if j < len(keys) else np.mean(v, axis=0)) for m, v in vals.items()}
        for k, key in enumerate(KEYS):
            for model, arr in numbers.items():
                out = arr[:, k]
                output["metrics"].append(
                    dict(**meta, model=model, metric=key, value=finite(out[0]), **interval(out))
                )
            for left, right in combinations(pred, 2):
                if left not in candidates and right not in candidates:
                    continue
                a, b = (left, right) if left in candidates else (right, left)
                delta = (numbers[b][:, k] - numbers[a][:, k]) * SIGN[k]
                output["paired"].append(
                    dict(
                        **meta,
                        candidate=a,
                        reference=b,
                        metric=key,
                        score=finite(numbers[a][0, k]),
                        reference_score=finite(numbers[b][0, k]),
                        gain=finite(delta[0]),
                        **interval(delta),
                    )
                )


def flags(z):
    assert np.isfinite(z).all()
    neg = (z < 0).any(1)
    zero = (z <= 0).any(1)
    dec = (np.diff(z, axis=1) < 0).any(1)
    return {
        "n": len(z),
        "negative": int(neg.sum()),
        "nonpositive": int(zero.sum()),
        "decreasing": int(dec.sum()),
        "negative_or_decreasing": int((neg | dec).sum()),
        "bad": int((zero | dec).sum()),
        "bad_pct": float(100 * (zero | dec).mean()),
    }
