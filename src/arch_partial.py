"""CPU-only audit of the December 28 stop before seed 1. No training entry point."""

import hashlib
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from arch_close import recompute, sha
from arch_data import OUT, membership
from arch_eval import KEYS, paired
from arch_multiseed import compute
from arch_stats import draws
from harness import emit, read
from q3data import C3, O, write
from q3metrics import partition, targets

LOG = Path("./tmp/q34_arch_seeds.log")
DEST = OUT / "close_spb19"
REFS = ("spb_single", "spb_multi")
RECIPES = ("transfer", "affinity")
SEEDS = (7, 19)


def status():
    lines = LOG.read_text().splitlines()
    events = [json.loads(x) for x in lines if x.startswith('{"time":')]
    assert [e["event"] for e in events] == [
        "job_launching",
        "attempt_started",
        "attempt_finished",
        "job_finished",
    ]
    assert events[-1]["status"] == "failed" and events[-1]["exit_code"] == 1
    assert [v for v in lines if v.startswith("Seed set to ")] == ["Seed set to 19"] * 10
    assert any("arch_data.py" in line and "in gpu" in line for line in lines)
    (error,) = [x for x in lines if x.startswith("RuntimeError: ")]
    card, free, draw, limit = map(float, error.split(": ")[1].split(","))
    assert card == 1 and draw >= 0.9 * limit
    complete = [
        (k, int(f))
        for k, f in re.findall(r"^(spb_single|spb_multi) ([0-4]) \{", "\n".join(lines), re.MULTILINE)
    ]
    assert sorted(complete) == sorted((k, i) for k in REFS for i in range(5))
    return {
        "job_id": "3488c6e8-d707-4609-baca-921f3133f923",
        "original_id": "eb816d77-4122-4f03-ab55-874e544ca6f4",
        "end_utc": events[-1]["time"],
        "exit_code": 1,
        "stop_before_seed": 1,
        "attempts": 1,
        "gpu": int(card),
        "free_MiB": int(free),
        "power_W": draw,
        "limit_W": limit,
        "gate_W": limit * 0.9,
        "scope": "Only seeds 7 and 19. Original three-seed statistics unavailable from this run.",
    }


def weights(job):
    kind, f, train, t = job
    base = OUT / "spb19" / kind / str(f)
    log = json.loads((base / "training.json").read_bytes())
    width = 1 if kind == "spb_single" else 3
    assert (log["task"], log["seed"], log["fold"], log["kind"]) == ("B", 19, f, kind)
    assert log["params"] == 153332628 + (width - 1) * 513
    curve = np.asarray(log["curve"], float)
    assert curve.shape == (20, 3) and np.isfinite(curve).all()
    assert np.array_equal(curve[:, 0], np.arange(20))
    raw = (base / "best.pt").read_bytes()
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    idx = int(np.argmin(curve[:, 1]))
    assert ck["epoch"] == idx and ck["val"] == curve[idx, 1]
    np.testing.assert_allclose(log["val_replay"], ck["val"], rtol=0.005, atol=1.0e-5)
    labels = np.stack([t[c][:width] for c in train])
    np.testing.assert_allclose(ck["mu"].numpy(), np.nanmean(labels, axis=0), rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(
        ck["std"].numpy(), np.nanstd(labels, axis=0).clip(min=1.0e-6), rtol=1.0e-6, atol=1.0e-7
    )
    assert ck["state"]["head.0.weight"].shape == (width, 512)
    assert all(np.isfinite(a.numpy()).all() for a in ck["state"].values())
    print("verified", kind, f, idx, flush=True)
    return {
        "model": kind,
        "seed": 19,
        "fold": f,
        "epochs": len(curve),
        "train": len(train),
        "best_epoch": idx,
        "validation_mae": ck["val"],
        "logged_replay_mae": log["val_replay"],
        "checkpoint": str(base / "best.pt"),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def check_folds(kind, folds, truth):
    base = OUT / "spb19" / kind
    with np.load(base / "oof.npz") as z:
        ids = list(z["ids"])
        y, pred = z["y"], z["pred"]
    assert ids == [c for part in folds for c in part] and len(set(ids)) == 1083
    assert y.shape == pred.shape == (1083, 1) and np.isfinite(pred).all() and (pred > 0).all()
    np.testing.assert_allclose(y[:, 0], [truth[c] for c in ids], rtol=1.0e-6)
    start = 0
    for f, part in enumerate(folds):
        with np.load(base / str(f) / "pred.npz") as z:
            assert list(z["ids"]) == part
            np.testing.assert_array_equal(z["pred"], pred[start : start + len(part), 0])
        start += len(part)
    metrics = json.loads((base / "metrics.json").read_bytes())
    assert metrics["n"] == start
    np.testing.assert_allclose(recompute(y, pred), [metrics[k] for k in KEYS], rtol=1.0e-9)


def main():
    torch.set_num_threads(1)
    report = status()
    meta, pop, folds = membership()
    ids = pop[C3]
    t = targets(C3, ids)
    truth = {r["id"]: float(r["6"]) for r in read(O / (C3 + ".csv")) if r["id"] in t}
    family = np.array([meta[c]["group"] for c in ids])
    assert len(ids) == len(truth) == 1083 and len(set(family)) == 593
    fold_by_id = {c: f for f, part in enumerate(folds[C3]) for c in part}
    fold = np.array([fold_by_id[c] for c in ids])
    y = np.exp(np.array([[t[c][0]] for c in ids], float))
    for kind in REFS:
        check_folds(kind, folds[C3], truth)
    print("both 19 OOF exports match all ten fold files", flush=True)
    DEST.mkdir(exist_ok=True)
    checkpoints = [(kind, f, partition(folds[C3], f)[0], t) for kind in REFS for f in range(5)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        logs = list(pool.map(weights, checkpoints))
    assert len({r["sha256"] for r in logs}) == 10
    emit(DEST / "checkpoints.csv", logs)
    paths = [LOG, OUT / "close_spb7/metrics.csv"]
    metrics = []
    models = {}
    for model in (*REFS, *RECIPES):
        predictions = []
        for s in SEEDS:
            root = OUT / f"spb{s}" / model if model in REFS else OUT / model / "full" / str(s) / C3
            path = root / "oof.npz"
            paths.append(path)
            z = paired(path, ids, y)
            predictions.append(z)
            for f in [0, 1, 2, 3, 4, "all"]:
                take = fold == f if f != "all" else np.ones(len(ids), bool)
                metrics.append(
                    dict(
                        seed=s,
                        model=model,
                        fold=f,
                        n=int(take.sum()),
                        **dict(zip(KEYS, recompute(y[take], z[take]))),
                    )
                )
        models[model] = np.stack(predictions)
    for r in read(OUT / "close_spb7/metrics.csv"):
        (a,) = [
            v for v in metrics if v["seed"] == 7 and v["model"] == r["model"] and str(v["fold"]) == r["fold"]
        ]
        np.testing.assert_allclose([a[k] for k in KEYS], [float(r[k]) for k in KEYS], atol=1.0e-10)
    emit(DEST / "metrics.csv", metrics)
    w, fam = draws(family, fold, 2000)
    rows = []
    for kind in REFS:
        for candidate in RECIPES:
            stats, byfold = compute(y, models[candidate], models[kind], w, fam, fold)
            for j, k in enumerate(KEYS):
                assert stats[j]["metric"] == k
                deltas = []
                for i, s in enumerate(SEEDS):
                    for f in [0, 1, 2, 3, 4, "all"]:
                        values = {r["model"]: r[k] for r in metrics if r["seed"] == s and r["fold"] == f}
                        delta = (values[kind] - values[candidate]) * (-1 if k == "r2" else 1)
                        if f == "all":
                            deltas.append(delta)
                        else:
                            np.testing.assert_allclose(delta, byfold[i, f, j], atol=1.0e-9)
                np.testing.assert_allclose(np.mean(deltas), stats[j]["seed_mean_gain"], atol=1.0e-9)
                rows.append(
                    dict(
                        candidate=candidate,
                        reference=kind,
                        seed7_gain=deltas[0],
                        seed19_gain=deltas[1],
                        **stats[j],
                    )
                )
        paths.extend([OUT / "spb19" / kind / "metrics.json"])
        paths.extend(
            OUT / "spb19" / kind / str(i) / f for i in range(5) for f in ("training.json", "pred.npz")
        )
    emit(DEST / "partial_paired_7_19.csv", rows)
    report.update(
        checked_folds=len(logs),
        seed19_exports=2,
        paired_seeds=list(SEEDS),
        families=len(set(family)),
        rows_per_model=len(ids),
        bootstrap_reps=2000,
        seed19_checks="checkpoint, train-only label scaling, validation replay metadata, per-ID predictions and metrics",
    )
    write(DEST / "verified.json", report)
    paths.extend(
        [DEST / f for f in ("checkpoints.csv", "metrics.csv", "partial_paired_7_19.csv", "verified.json")]
    )
    paths.append(Path(__file__).resolve())
    (DEST / "evidence.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in paths))
    print(report, flush=True)


if __name__ == "__main__":
    main()
