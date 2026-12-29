"""Validate saved normalization, raw holdout scores and CIs with explicit resampling."""

import json
import os

import numpy as np
import torch

from arch_coal import COLUMNS, DEST, KINDS, NAMES, ROOT, inputs
from arch_coal_export import FLOOR, GROUPS, loader
from arch_process_export import digest
from harness import read, restore
from q3data import write


def verify_checkpoints(y):
    train = y[:4996].astype(float)
    expected = [np.nanmean(train, 0), np.nanstd(train, 0)]
    for model in KINDS:
        path = ROOT / model
        info = json.loads((path / "fit.json").read_text())
        assert digest(path / "best.pt") == info["sha256"]
        ck = restore(path)
        assert info["best_val"] == ck["val"] and info["epoch"] == ck["epoch"]
        assert all(np.isfinite(t.numpy()).all() for t in ck["state"].values())
        if model == "spb_multi":
            actual = [ck[k].numpy() for k in ("mu", "std")]
            assert ck["state"]["head.0.weight"].shape == (14, 512)
        else:
            actual = [ck["state"][k].numpy()[COLUMNS] for k in ("target_mean", "target_std")]
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-7)


def verify_curves(ids):
    raw = {}
    replay = {}
    audit = read(DEST / "violations.csv")
    for model in KINDS:
        with np.load(ROOT / model / "pred.npz") as a:
            assert list(a["ids"]) == ids
            m = a["pred"].astype(float)
        for filename in ["raw_pred.csv", "pred.csv"]:
            rows = read(DEST / model / filename)
            table = {(r["sample_id"], r["task"]): float(r["prediction"]) for r in rows}
            assert len(table) == len(rows) == 2800
            arr = np.array([[table[c, k] for k in NAMES] for c in ids])
            if filename == "raw_pred.csv":
                np.testing.assert_array_equal(arr, m)
                raw[model] = arr
            else:
                fix = m.copy()
                fix[:, :7] = np.where(m[:, :7] <= 0, FLOOR, m[:, :7])
                np.testing.assert_array_equal(arr, fix)
                replay[model] = arr
        for r in audit:
            if r["model"] != model:
                continue
            use = [range(5), range(5, 7)]
            if r["gas"] != "either":
                use = [use[int(r["gas"] == "N2")]]
            tol = float(r["tolerance"])
            neg = {i for i, line in enumerate(m) for js in use if any(line[k] < -tol for k in js)}
            dec = {
                i
                for i, line in enumerate(m)
                for js in use
                if any(line[k + 1] - line[k] < -tol for k in js[:-1])
            }
            assert tuple(int(r[k]) for k in ["negative_ids", "decreasing_ids", "any_bad_ids"]) == (
                len(neg),
                len(dec),
                len(neg | dec),
            )
    loader(DEST, ids, replay)
    return np.stack(list(raw.values()), axis=-1)


def explicit(y, z, family):
    groups, inv = np.unique(family, return_inverse=True)
    counts = np.random.default_rng(4417).multinomial(
        len(groups), np.ones(len(groups)) / len(groups), size=2000
    )
    count = 0
    worst = 0.0
    for row in read(DEST / "paired.csv"):
        if row["metric"] != "mae":
            continue
        panel = row["panel"]
        sl = GROUPS[panel]
        differences = []
        for rep in np.vstack([np.ones(len(groups), int), counts]):
            ii = np.repeat(np.arange(len(family)), rep[inv])
            scores = []
            for j in range(sl.start, sl.stop):
                keep = ii[np.isfinite(y[ii, j])]
                t = y[keep, j]
                if len(t) < 2 or t.var() == 0:
                    break
                err = np.abs(z[keep, j, :] - t[:, None])
                tail = err >= np.percentile(err, 95, axis=0)
                values = np.stack(
                    [
                        err.mean(0),
                        1 - (err**2).mean(0) / t.var(),
                        (np.sort(err, axis=0)[-5:] ** 2).sum(0),
                        np.sqrt(((err**2) * tail).sum(0) / tail.sum(0)),
                    ]
                )
                scores.append(values)
            else:
                all_scores = np.mean(scores, 0)
                differences.append((all_scores[:, 0] - all_scores[:, 1]) * [1, -1, 1, 1])
        assert len(differences) == 1 + int(row["valid_draws"])
        actual = np.vstack([differences[0], np.percentile(differences[1:], [2.5, 97.5], axis=0)])
        expected = np.array(
            [
                [float(r[k]) for r in read(DEST / "paired.csv") if r["panel"] == panel]
                for k in ("gain", "ci_low", "ci_high")
            ]
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
        worst = max(worst, float(abs(actual - expected).max()))
        count += actual.shape[1]
    assert count == 16
    return worst


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(1)
    meta, split, _, y, _ = inputs()
    ids = split[2]
    verify_checkpoints(y)
    z = verify_curves(ids)
    maximum = explicit(y[-200:].astype(float), z, [meta[c]["group"] for c in ids])
    report = {
        "manifest_sha256": digest(DEST / "SHA256SUMS"),
        "checkpoints": 2,
        "raw_curves": 400,
        "pairs": 16,
        "checked_limits": 32,
        "max_difference": maximum,
    }
    write(ROOT / "verified.json", report)
    print(report)
