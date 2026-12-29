"""C3 matched pilot recipes, three seeds. CPU-only verification after the GPU jobs."""

import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from arch_close import recompute
from arch_core_compare import signed_rank
from arch_data import OUT, membership
from arch_eval import KEYS, SEEDS, paired
from arch_multiseed import SIGN, compute
from arch_process_export import digest, manifest
from arch_stats import draws
from harness import emit, read
from q3data import C3, O, write
from q3metrics import partition, targets

BASES = ("spb_single", "spb_multi")
CANDIDATE = "phys"
MODELS = (*BASES, CANDIDATE)
DEST = OUT / "close_c3_1_7_19"


def sources():
    recorded = {}
    for stage in ("close_21", "close_spb7", "close_spb19"):
        for line in (OUT / stage / "evidence.sha256").read_text().splitlines():
            h, name = line.split("  ", 1)
            p = Path(name)
            if p.name == "oof.npz" or p.name == "checkpoints.csv":
                assert recorded.setdefault(p, h) == h
    for s in [7, 19]:
        p = OUT / f"close_spb{s}" / "checkpoints.csv"
        assert digest(p) == recorded[p]
        logs = read(p)
        assert len(logs) == 10
        for row in logs:
            recorded[Path(row["path"] if s == 7 else row["checkpoint"])] = row["sha256"]
    return recorded


def folder(seed, kind, fold):
    if seed == 7 and fold < 2:
        return O / "runs/B" / f"7-{fold}" / kind
    return OUT / f"spb{seed}" / kind / str(fold)


def audit_weights(job):
    seed, kind, f, parts, t, prior = job
    train, val, ev = parts
    base = folder(seed, kind, f)
    if seed == 7 and f < 2 and kind == "spb_single":
        base = base / "0"
    path = base / "best.pt"
    record = json.loads((base / "training.json").read_bytes())
    width = 1 if kind == "spb_single" else 3
    assert (record["task"], record["kind"], record["fold"], record["seed"]) == ("B", kind, f, seed)
    assert record["params"] == 153332628 + 513 * (width - 1)
    curve = np.array(record["curve"])
    assert curve.shape == (20, 3) and np.isfinite(curve).all() and np.array_equal(curve[:, 0], np.arange(20))
    k = int(curve[:, 1].argmin())
    assert record["steps"] > 0
    if seed == 1:
        assert record["smi"].startswith("1,") and record["peak_reserved"] <= record["cap"]
    raw = path.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    if seed != 1:
        assert prior[path] == h
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    assert ck["epoch"] == k and ck["val"] == curve[k, 1]
    assert ck["state"]["head.0.weight"].shape == (width, 512)
    assert all(np.isfinite(v.numpy()).all() for v in ck["state"].values())
    labels = np.stack([t[c][:width] for c in train])
    np.testing.assert_allclose(ck["mu"].numpy(), np.nanmean(labels, 0), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ck["std"].numpy(), np.nanstd(labels, 0).clip(min=1e-6), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(record["val_replay"], ck["val"], rtol=0.005, atol=1e-5)
    print("checked", seed, kind, f, flush=True)
    return {
        "seed": seed,
        "model": kind,
        "fold": f,
        "train": len(train),
        "validation": len(val),
        "evaluation": len(ev),
        "epochs": 20,
        "best_epoch": k,
        "params": record["params"],
        "steps": record["steps"],
        "selected_val": ck["val"],
        "logged_replay": record["val_replay"],
        "checkpoint": str(path),
        "sha256": h,
    }


def verify_predictions(seed, model, ids, folds, y, prior, evidence):
    path = (
        OUT / f"spb{seed}" / model if model in BASES else OUT / "transfer/full" / str(seed) / C3
    ) / "oof.npz"
    evidence[path] = digest(path)
    if seed != 1 or model == CANDIDATE:
        assert prior[path] == evidence[path]
    z = paired(path, ids, y)
    assert (z > 0).all()
    order = [c for part in folds for c in part]
    with np.load(path) as d:
        assert list(d["ids"]) == order
        unrolled = d["pred"][:, 0]
        original = d["y"][:, :1]
    if model in BASES:
        metrics_path = path.parent / "metrics.json"
        evidence[metrics_path] = digest(metrics_path)
        reported = json.loads(metrics_path.read_bytes())
        np.testing.assert_allclose(
            recompute(original, unrolled[:, None]), [reported[k] for k in KEYS], rtol=1e-9
        )
    pos = 0
    for f, part in enumerate(folds):
        if model in BASES and seed == 7 and f < 2:
            file = folder(seed, model, f) / "pred.csv"
            rows = read(file)
            assert [r["sample_id"] for r in rows] == part and all(int(r["seed"]) == 7 for r in rows)
            pred = [float(r["prediction"]) for r in rows]
        elif model in BASES:
            file = folder(seed, model, f) / "pred.npz"
            with np.load(file) as d:
                assert list(d["ids"]) == part
                pred = d["pred"]
        else:
            file = path.parent / str(f) / "pred.npz"
            with np.load(file) as d:
                assert list(np.array(ids)[d["idx"]]) == part
                pred = d["z"][:, 0]
                assert (d["z"] > 0).all()
                np.testing.assert_allclose(pred, d["z"][:, 1] / d["z"][:, 2], rtol=5e-6)
        evidence[file] = digest(file)
        np.testing.assert_array_equal(unrolled[pos : pos + len(part)], pred)
        pos += len(part)
    assert pos == len(ids)
    return z


def explicit_check(y, models, family, fold, stats):
    # Expand actual rows for the second implementation. Reuse the same draw for all models and seeds.
    groups, inv = np.unique(family, return_inverse=True)
    rng = np.random.default_rng(4417)
    w = np.zeros((2000, len(groups)), int)
    for f in range(5):
        g = np.unique(inv[fold == f])
        assert np.array_equal(np.isin(inv, g), fold == f)
        w[:, g] = rng.multinomial(len(g), [1 / len(g)] * len(g), size=len(w))
    e = abs(np.stack([models[m][:, :, 0] for m in MODELS], axis=1) - y[:, 0])
    samples = []
    for row in w:
        ii = np.repeat(np.arange(len(y)), row[inv])
        r = e[:, :, ii]
        threshold = np.percentile(r, 95, axis=2, keepdims=True)
        p95 = np.sqrt(np.nanmean(np.where(r >= threshold, r * r, np.nan), axis=2))
        samples.append(
            np.stack(
                [
                    r.mean(2),
                    1 - (r**2).mean(2) / y[ii].var(),
                    (np.sort(r, axis=2)[:, :, -5:] ** 2).sum(2),
                    p95,
                ],
                axis=2,
            ).mean(0)
        )
    a = np.array(samples)
    errors = []
    for r in stats:
        k = KEYS.index(r["metric"])
        ci = np.percentile((a[:, MODELS.index(r["reference"]), k] - a[:, -1, k]) * SIGN[k], [2.5, 97.5])
        errors.append(abs(ci - [r["ci_low"], r["ci_high"]]).max())
    assert max(errors) < 1e-9
    return float(max(errors))


def main(archive):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(1)
    seeds = (7, 19) if archive else SEEDS
    meta, pop, parts = membership()
    ids = pop[C3]
    t = targets(C3, ids)
    y = np.exp(np.array([[t[c][0]] for c in ids], dtype=float))
    folds = parts[C3]
    by_id = {c: f for f, part in enumerate(folds) for c in part}
    fold = np.array([by_id[c] for c in ids])
    family = np.array([meta[c]["group"] for c in ids])
    assert len(set(ids)) == len(ids) == 1083 and len(set(family)) == 593
    prior = sources()
    evidence = {}
    models = {
        m: np.stack([verify_predictions(s, m, ids, folds, y, prior, evidence) for s in seeds]) for m in MODELS
    }
    print("Verified fold outputs", seeds, flush=True)
    jobs = [(s, k, f, partition(folds, f), t, prior) for s in seeds for k in BASES for f in range(5)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = list(pool.map(audit_weights, jobs))
    assert len({r["sha256"] for r in checks}) == len(seeds) * 10
    for r in checks:
        p = Path(r["checkpoint"])
        evidence[p] = r["sha256"]
        evidence[p.parent / "training.json"] = digest(p.parent / "training.json")
    weight, group = draws(family, fold, 2000)
    metrics = []
    for m, a in models.items():
        for s, z in zip(seeds, a, strict=True):
            for f in [0, 1, 2, 3, 4, "all"]:
                ok = fold == f if f != "all" else np.ones(len(ids), bool)
                metrics.append(
                    dict(
                        seed=s,
                        model=m,
                        fold=f,
                        n=int(ok.sum()),
                        **dict(zip(KEYS, recompute(y[ok], z[ok]), strict=True)),
                    )
                )
    summary = []
    for m in MODELS:
        rows = [r for r in metrics if r["fold"] == "all" and r["model"] == m]
        summary.append(dict(model=m, n_seeds=len(seeds), **{k: np.mean([v[k] for v in rows]) for k in KEYS}))
    previous = read(OUT / "close_spb19/partial_paired_7_19.csv")
    stats = []
    for base in BASES:
        comparisons, delta = compute(y, models[CANDIDATE], models[base], weight, group, fold)
        for j, k in enumerate(KEYS):
            row = comparisons[j]
            gains = []
            for i, s in enumerate(seeds):
                for f in [0, 1, 2, 3, 4, "all"]:
                    vals = {r["model"]: r[k] for r in metrics if r["fold"] == f and r["seed"] == s}
                    g = (vals[base] - vals[CANDIDATE]) * SIGN[j]
                    if f == "all":
                        gains.append(g)
                    else:
                        np.testing.assert_allclose(g, delta[i, f, j], atol=1e-10)
            test = signed_rank(delta[:, :, j].mean(0))
            assert row["fold_wilcoxon_p"] == test["p_two_sided"]
            assert row["seed_wilcoxon_p"] == signed_rank(gains)["p_two_sided"]
            np.testing.assert_allclose(np.mean(gains), row["seed_mean_gain"], atol=1e-10)
            old = next(
                r
                for r in previous
                if r["candidate"] == "transfer" and r["reference"] == base and r["metric"] == k
            )
            np.testing.assert_allclose(
                gains[-2:], [float(old["seed7_gain"]), float(old["seed19_gain"])], atol=1e-10
            )
            stats.append(
                dict(
                    reference=base,
                    candidate=CANDIDATE,
                    **{f"seed{s}_gain": v for s, v in zip(seeds, gains, strict=True)},
                    fold_W=test["W"],
                    **row,
                )
            )
    diff = explicit_check(y, models, family, fold, stats)
    report = {
        "seeds": list(seeds),
        "n_ids": len(ids),
        "n_families": len(set(family)),
        "n_folds": 5,
        "checkpoints_verified": len(checks),
        "errors": "MAE, sum of five largest squared residuals, and RMSE of errors at or above the 95th absolute error percentile in physical S_inf units.",
        "recipe": "Same pilot B reference recipe across seeds. Seed 1 is separate from the Q3 cosine reference. Candidates are transfer/full with the original Phys Henry prior.",
        "paired": "Mean of per-seed reference minus Phys error, reversed for R2. Positive favors Phys. Percentile 95% intervals from 2000 shared within-fold family draws, RNG 4417, marginal and conditional on fitted models. Seeds are paired, never treated as extra families or folds.",
        "tests": "Two-sided exact Wilcoxon on five seed-averaged paired fold gains and separately on three OOF seed gains in final mode. MAE family test averages each family's paired absolute-error gains across seeds and IDs, with SciPy auto signed rank.",
        "verification": "Validation replay in training logs, selected checkpoint, training-only scales, finite weights, fold and per-ID exports. Second bootstrap implementation repeats actual rows.",
        "max_ci_endpoint_difference": diff,
    }
    print(report, flush=True)
    if archive:
        print("Archive check only")
        return
    stage = OUT / ".c3_final_stage"
    stage.mkdir(exist_ok=True)
    emit(stage / "paired.csv", stats)
    emit(stage / "metrics.csv", metrics)
    emit(stage / "mean_scores.csv", summary)
    emit(stage / "checkpoints.csv", checks)
    emit(
        stage / "aligned.csv",
        [
            dict(
                sample_id=c,
                fold=fold[i],
                family=family[i],
                truth=y[i, 0],
                **{f"{m}_{s}": a[j, i, 0] for m, a in models.items() for j, s in enumerate(seeds)},
            )
            for i, c in enumerate(ids)
        ],
    )
    write(stage / "verified.json", report)
    (stage / "inputs.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(evidence.items())))
    manifest(stage)
    if DEST.exists():
        assert {p.name: digest(p) for p in stage.iterdir()} == {p.name: digest(p) for p in DEST.iterdir()}
        for p in stage.iterdir():
            p.unlink()
        stage.rmdir()
    else:
        stage.rename(DEST)
    print(summary, stats, DEST, digest(DEST / "SHA256SUMS"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check-archive", action="store_true")
    main(cli.parse_args().check_archive)
