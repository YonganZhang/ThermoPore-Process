"""CPU verification and family-paired scoring of independent cross-material OOF outputs."""

import os
from pathlib import Path

import numpy as np
import torch
from lightgbm import Booster

from blind_cross_fit import NAMES, PATH, WEIGHT, Head, arrays, partition
from blind_freeze import H, X, create, digest, jsonfile, verify
from blind_inventory import CROSS
from blind_stats import flags, score_panel
from harness import emit, read, restore


@torch.no_grad()
def replay(model, root, key, x, y, f, fam, ids):
    with np.load(root / "oof.npz") as d:
        assert list(d["ids"]) == ids and np.array_equal(f, d["fold"])
        z = d["pred"]
    assert z.shape == y.shape and np.isfinite(z).all()
    rows = []
    for i in range(5):
        tr, va, ev = partition(f, fam, i)
        folder = root / str(i)
        bad = None
        if model == "unified":
            report = jsonfile(folder / "fit.json")
            bad = report["bad"]
            assert digest(folder / "best.pt") == report["sha256"]
            ck = restore(folder)
            best = min(report["curve"], key=lambda r: r[1])
            assert report["epoch"] == ck["epoch"] == best[0] and ck["key"] == key and ck["seed"] == 1
            assert report["sizes"] == [len(tr), len(va), len(ev)]
            xx = torch.tensor(x, dtype=torch.float32)
            net = Head(key, xx[tr], torch.tensor(y[tr], dtype=torch.float32)).eval()
            for k in ("mu", "sd", "ym", "ys"):
                torch.testing.assert_close(getattr(net, k), ck["state"][k], rtol=2e-5, atol=2e-5)
            net.load_state_dict(ck["state"], strict=True)
            check = float(
                ((net(xx[va]) - torch.tensor(y[va], dtype=torch.float32)).abs() / net.ys).nanmean(0).mean()
            )
            np.testing.assert_allclose(check, best[1], rtol=3e-5, atol=1e-6)
            out = net(xx[ev]).numpy()
        else:
            cols = 11 if model == "lightgbm" else 166
            out = np.stack(
                [
                    Booster(model_file=str(folder / f"tree{j}.txt")).predict(x[ev, :cols], num_threads=2)
                    for j in range(y.shape[1])
                ],
                1,
            )
        np.testing.assert_allclose(out, z[ev], rtol=5e-5, atol=2e-5)
        rows.append(
            {
                "dataset": key,
                "model": model,
                "fold": i,
                "train": len(tr),
                "validation": len(va),
                "eval": len(ev),
                "max_abs_replay_error": float(abs(out - z[ev]).max()),
                "analytical_bad": bad,
            }
        )
    return z, rows


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(2)
    for tag in ("unified", "trees"):
        info = jsonfile(X / (tag + "_run.json"))
        assert info["encoder"] == verify(WEIGHT) and info["code"] == digest(Path("src/blind_cross_fit.py"))
        assert info["features"] == digest(PATH) and info["folds"] == digest(X / "folds.csv")
    registry = read(X / "aliases.csv")
    for k in ["normalized_id", "sha256", "group", "canonical"]:
        assignments = {}
        for r in registry:
            assert assignments.setdefault(r[k], r["fold"]) == r["fold"]
    all_rows = {k: [] for k in ("metrics", "paired", "aligned", "replay", "violations")}
    for key in CROSS:
        ids, x, y, f, fam, names = arrays(key)
        pred = {}
        for m in NAMES:
            z, rr = replay(m, X / "runs" / key / m, key, x, y, f, fam, ids)
            pred[m] = z
            all_rows["replay"].extend(rr)
            if key == "cof":
                curves = z[:, [2, 0]]
                heat_wrong = int((z[:, 3] >= 0).sum())
            elif key == "ppn":
                curves = z
                heat_wrong = None
            else:
                curves = z[:, 1:]
                heat_wrong = int((z[:, 0] <= 0).sum())
            all_rows["violations"].append(
                dict(dataset=key, model=m, heat_sign_bad=heat_wrong, **flags(curves))
            )
        for j, target in enumerate(names):
            score_panel(
                key,
                target,
                [target],
                y[:, j : j + 1],
                {m: q[:, j : j + 1] for m, q in pred.items()},
                fam,
                f,
                all_rows,
                {"unified"},
            )
        for i, c in enumerate(ids):
            for j, k in enumerate(names):
                all_rows["aligned"].append(
                    dict(
                        dataset=key,
                        key=c,
                        family=fam[i],
                        fold=f[i],
                        target=k,
                        truth=y[i, j] if np.isfinite(y[i, j]) else None,
                        **{m: z[i, j] for m, z in pred.items()},
                    )
                )
        print(key, len(ids))
    for k, rows in all_rows.items():
        if k in ("metrics", "paired"):
            rows = [r for r in rows if r["target"] != "macro"]
        emit(X / (k + ".csv"), rows)
    assert len(read(X / "metrics.csv")) == 96 and len(read(X / "paired.csv")) == 64
    create(
        X / "scope.json",
        {
            "frozen_encoder": verify(WEIGHT),
            "initial_manifest": digest(H / "frozen.sha256"),
            "design": "Supervised transfer per material class. Grouped five-fold outer evaluation, next fold for validation, remaining three for training. No blind MOF labels. COF groups use topology net tokens, PPN groups numeric linker IDs and zeolites use periodic silicon coordination signatures to shell 6, with distance fallback when necessary. Proxies do not certify all chemically equivalent structures.",
            "duplicates": "Average repeated finite labels within normalized ID, then equal-weight ID means per identical raw CIF. Union aliases transitively across group keys. Mask missing labels, keep all predictions. See aliases.csv for conflicts.",
            "models": "Frozen 97862 seed-1 encoder with periodic insertion, fresh 6-site readout per fold. LightGBM with 11 structural descriptors and a second LightGBM with 166 structural and insertion features. No SpbNet cross-material fit. Its official grids were absent here and the blind 277 grid run took 328 seconds. A direct throughput extrapolation gives about 7 hours for grid generation alone.",
            "units": "Benchmark numeric units. COF low/high pressure values are unnamed in the header, treated as relative activities with a learned global ratio, a train-only log slope offset and signed negative qst. PPN uses 1 and 65 bar, with no supervised heat. Zeolites use a positive limiting heat and dimensionless slope. No mixture or process interpretation.",
            "uncertainty": "2000 paired draws of proxy groups within fold. Marginal 95% percentile bounds conditional on fitted predictions. Positive gain favors Unified.",
        },
    )


if __name__ == "__main__":
    main()
