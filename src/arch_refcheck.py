"""Independent CPU checks of archived and supplemental seed-7 C3 reference runs."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from arch_close import recompute
from arch_data import OUT, membership
from arch_eval import KEYS, paired
from harness import emit, read
from q3data import C3, O, write
from q3metrics import partition, targets

DEST = OUT / "close_spb7"
KINDS = ("spb_single", "spb_multi")
LOG = Path("./tmp/q34_arch_spb7.log")


def folder(kind, fold):
    if fold < 2:
        return O / "runs/B" / f"7-{fold}" / kind
    return OUT / "spb7" / kind / str(fold)


def check_weights(job):
    kind, f, split, t = job
    tr, va, ev = split
    path = folder(kind, f)
    if f < 2 and kind == "spb_single":
        path = path / "0"
    width = 1 if kind == "spb_single" else 3
    info = json.loads((path / "training.json").read_bytes())
    assert (info["task"], info["kind"], info["fold"], info["seed"]) == ("B", kind, f, 7)
    assert info["params"] == 153332628 + (width - 1) * 513
    curve = np.asarray(info["curve"])
    assert curve.shape == (20, 3) and np.isfinite(curve).all()
    assert list(curve[:, 0]) == list(range(20))
    k = int(np.argmin(curve[:, 1]))
    raw = (path / "best.pt").read_bytes()
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    assert ck["epoch"] == k and ck["val"] == curve[k, 1]
    np.testing.assert_allclose(info["val_replay"], ck["val"], rtol=0.005, atol=1.0e-5)
    train = np.stack([t[i][:width] for i in tr])
    np.testing.assert_allclose(ck["mu"].numpy(), np.nanmean(train, axis=0), rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(
        ck["std"].numpy(), np.nanstd(train, axis=0).clip(min=1.0e-6), rtol=1.0e-6, atol=1.0e-7
    )
    assert ck["state"]["head.0.weight"].shape == (width, 512)
    assert all(np.isfinite(x.numpy()).all() for x in ck["state"].values())
    print("checked", kind, f, k, flush=True)
    return {
        "model": kind,
        "fold": f,
        "seed": 7,
        "train": len(tr),
        "val": len(va),
        "eval": len(ev),
        "params": info["params"],
        "epochs": 20,
        "steps": info["steps"],
        "best_epoch": k,
        "stored_validation_mae": ck["val"],
        "replayed_validation_mae": info["val_replay"],
        "abs_diff": abs(info["val_replay"] - ck["val"]),
        "source": "pilot" if f < 2 else "supplement",
        "path": str(path / "best.pt"),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def collect(kind, folds, truth):
    base = OUT / "spb7" / kind
    with np.load(base / "oof.npz") as z:
        expected = [c for part in folds for c in part]
        assert list(z["ids"]) == expected and len(set(expected)) == 1083
        y = z["y"]
        pred = z["pred"]
        assert pred.shape == y.shape == (1083, 1) and np.isfinite(pred).all() and (pred > 0).all()
        np.testing.assert_allclose(y[:, 0], [truth[c] for c in expected], rtol=1.0e-6)
        offset = 0
        for f, part in enumerate(folds):
            d = folder(kind, f)
            if f < 2:
                for file, col in [("pred.csv", "prediction"), ("truth.csv", "truth")]:
                    rows = read(d / file)
                    assert [r["sample_id"] for r in rows] == part and all(int(r["seed"]) == 7 for r in rows)
                    v = np.array([float(r[col]) for r in rows])
                    if col == "truth":
                        np.testing.assert_allclose(v, [truth[c] for c in part], rtol=1.0e-6)
                    else:
                        fold_pred = v
            else:
                with np.load(d / "pred.npz") as source:
                    assert list(source["ids"]) == part
                    fold_pred = source["pred"]
            np.testing.assert_array_equal(fold_pred, pred[offset : offset + len(part), 0])
            offset += len(part)
        reported = json.loads((base / "metrics.json").read_bytes())
        assert reported["n"] == offset
        np.testing.assert_allclose(recompute(y, pred), [reported[k] for k in KEYS], rtol=1.0e-9)
    return base / "oof.npz"


def check_intervals():
    """Expand repeated families into rows to cross-check the weighted implementation."""
    data = read(DEST / "aligned.csv")
    stats = read(DEST / "paired.csv")
    cols = [*KINDS, "transfer", "affinity"]
    y = np.array([float(r["truth"]) for r in data])
    errors = np.abs(np.array([[float(r[c]) for c in cols] for r in data]) - y[:, None])
    fold = np.array([int(r["fold"]) for r in data])
    groups, inv = np.unique([r["family"] for r in data], return_inverse=True)
    rng = np.random.default_rng(4417)
    counts = np.zeros((2000, len(groups)), dtype=int)
    for f in range(5):
        j = np.unique(inv[fold == f])
        assert np.array_equal(np.isin(inv, j), fold == f)
        counts[:, j] = rng.multinomial(len(j), np.ones(len(j)) / len(j), size=len(counts))
    scores = []
    for sample in counts:
        idx = np.repeat(np.arange(len(y)), sample[inv])
        r = errors[idx]
        threshold = np.percentile(r, 95, axis=0)
        p95 = np.sqrt(np.nanmean(np.where(r >= threshold, r * r, np.nan), axis=0))
        scores.append(
            np.stack(
                [r.mean(0), 1 - (r * r).mean(0) / y[idx].var(), (np.sort(r, axis=0)[-5:] ** 2).sum(0), p95],
                axis=1,
            )
        )
    a = np.stack(scores)
    worst = 0.0
    assert len(stats) == 16
    for row in stats:
        j = KEYS.index(row["metric"])
        gain = a[:, cols.index(row["reference"]), j] - a[:, cols.index(row["candidate"]), j]
        ci = np.quantile(gain * (-1 if j == 1 else 1), [0.025, 0.975])
        err = np.max(abs(ci - np.array([float(row["ci_low"]), float(row["ci_high"])])))
        assert err < 1e-9
        worst = max(worst, float(err))
    write(
        DEST / "bootstrap_check.json",
        {
            "method": "explicit row replication from fold-stratified multinomial family counts",
            "pairs": 4,
            "intervals": len(stats),
            "resamples": len(counts),
            "max_abs_endpoint_delta": worst,
        },
    )


def audit():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    event = json.loads(LOG.read_text().splitlines()[-1])
    assert event["event"] == "job_finished" and event["status"] == "completed" and event["exit_code"] == 0
    meta, pop, folds = membership()
    ids = pop[C3]
    t = targets(C3, ids)
    truth = {r["id"]: float(r["6"]) for r in read(O / (C3 + ".csv")) if r["id"] in t}
    assert len(truth) == len(ids) == 1083
    family = np.array([meta[c]["group"] for c in ids])
    fold_by_id = {c: f for f, part in enumerate(folds[C3]) for c in part}
    fold = np.array([fold_by_id[c] for c in ids])
    assert len(set(family)) == 593
    y = np.exp(np.array([[t[c][0]] for c in ids], float))
    models = {kind: paired(collect(kind, folds[C3], truth), ids, y) for kind in KINDS}
    for name in ("transfer", "affinity"):
        models[name] = paired(OUT / name / "full/7" / C3 / "oof.npz", ids, y)
    scores = []
    for f in [0, 1, 2, 3, 4, "all"]:
        take = fold == f if f != "all" else np.ones(len(ids), bool)
        for kind, z in models.items():
            scores.append(
                dict(
                    fold=f,
                    model=kind,
                    seed=7,
                    n=int(take.sum()),
                    **dict(zip(KEYS, recompute(y[take], z[take]))),
                )
            )
    emit(DEST / "metrics.csv", scores)
    emit(
        DEST / "aligned.csv",
        [
            dict(
                sample_id=c,
                family=family[i],
                fold=fold[i],
                truth=y[i, 0],
                **{k: v[i, 0] for k, v in models.items()},
            )
            for i, c in enumerate(ids)
        ],
    )
    stats = []
    for recipe, source in [("affinity", "affinity_checked"), ("transfer", "base_checked")]:
        d = OUT / f"{source}_c3_paired_7"
        intervals = read(d / "gains.csv")
        assert len(intervals) == 8
        for r in intervals:
            k = r["metric"]
            ref = r["reference"]
            assert int(r["seed_count"]) == 1 and int(r["fold_wins"]) == 5
            assert float(r["fold_wilcoxon_p"]) == 0.0625 and float(r["ci_low"]) > 0
            for f in [0, 1, 2, 3, 4, "all"]:
                values = {v["model"]: v[k] for v in scores if v["fold"] == f}
                delta = (values[ref] - values[recipe]) * (-1 if k == "r2" else 1)
                assert delta > 0
                if f == "all":
                    np.testing.assert_allclose(delta, float(r["seed_mean_gain"]), atol=1e-9)
            stats.append(dict(candidate=recipe, **r))
    emit(DEST / "paired.csv", stats)
    check_intervals()
    jobs = [(kind, f, partition(folds[C3], f), t) for kind in KINDS for f in range(5)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        weights = list(pool.map(check_weights, jobs))
    assert len({r["sha256"] for r in weights}) == 10
    emit(DEST / "checkpoints.csv", weights)
    summary = {
        "job": "f64f7bb3-d6b1-4b6e-86d7-febdf858078a",
        "finished": event["time"],
        "seed": 7,
        "rows": len(ids),
        "families": len(set(family)),
        "models": list(models),
        "pilot_checkpoints": 4,
        "supplemental_checkpoints": 6,
        "validation_replay_max_abs_delta": max(r["abs_diff"] for r in weights),
        "bootstrap_reps": 2000,
        "fold_wilcoxon_p": 0.0625,
    }
    write(DEST / "verified.json", summary)
    print(summary)


if __name__ == "__main__":
    audit()
