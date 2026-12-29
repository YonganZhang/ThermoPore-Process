"""CPU verification of the frozen encoder transfer, fold-local checkpoints and exact OOF pairing."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from arch_arrays import get
from arch_close import recompute
from arch_core_compare import REPS, RNG, check_values, compare, physical, references
from arch_data import OUT, membership
from arch_eval import TASKS, paired, score
from arch_fusion_core import DEST, SOURCE
from arch_net import PoreCavNet
from arch_process_export import digest, manifest, verified
from arch_stats import draws
from arch_train import check
from arch_unified_cache import ROOT
from harness import emit, restore
from q3data import C3, Q, write
from q3metrics import CH, columns, partition

REVIEW = ROOT / "core_review"
NAME = "unified_seed1"
BASES = ("lightgbm", "spb_multi", "geo", "phys_seed1", "phys_ensemble")


@torch.no_grad()
def replay(task, ids, y, meta, pop, folds, latent, run, sources, *, directory=DEST, seed=1):
    root = directory / task
    fpath = root / "oof.npz"
    sources[fpath] = digest(fpath)
    z = paired(fpath, ids, y)
    names, (x, n, e, prior, labels) = get(task, pop)
    assert names == ids
    lookup = {c: i for i, c in enumerate(ids)}
    inputs = [torch.as_tensor(a) for a in (np.c_[x, np.stack([latent[c] for c in ids])], n, e, prior, labels)]
    with np.load(fpath) as d:
        assert list(d["ids"]) == [c for part in folds[task] for c in part]
    checks = []
    for f in range(5):
        parts = partition(folds[task], f)
        for key in ("group", "sha256"):
            sets = [{s for c in part for s in meta[c][key].split("|")} for part in parts]
            assert len(set.union(*sets)) == sum(map(len, sets))
        tr, va, ev = [torch.tensor([lookup[c] for c in p]) for p in parts]
        folder = root / str(f)
        for name in ("best.pt", "fit.json", "pred.npz"):
            sources[folder / name] = digest(folder / name)
        info = json.loads((folder / "fit.json").read_bytes())
        assert info["sizes"] == list(map(len, parts))
        assert info["physics"]["bad"] == 0 and info["physics"]["n"] == 2 * len(ev)
        assert [r[0] for r in info["curve"]] == list(range(4, 73, 4))
        best, _, value = min(info["curve"], key=lambda r: r[2])
        ck = restore(folder)
        for m in (ck, info):
            assert (m["task"], m["seed"], m["mode"], m["epoch"]) == (task, seed, "full", best)
        with np.load(folder / "pred.npz") as d:
            np.testing.assert_array_equal(d["idx"], ev.numpy())
            np.testing.assert_array_equal(d["z"], z[ev.numpy()])
            np.testing.assert_allclose(d["y"], y[ev.numpy()], rtol=1e-6, atol=1e-8, equal_nan=True)
        model = PoreCavNet(task, "full", inputs[0].shape[1]).eval()
        assert sum(p.numel() for p in model.parameters()) == info["params"] == run[task]
        model.calibrate(inputs[0][tr], inputs[1][tr], inputs[-1][tr])
        for key in ("mu", "sd", "node_mu", "node_sd", "target_mean", "target_std"):
            torch.testing.assert_close(ck["state"][key], getattr(model, key), rtol=2e-5, atol=2e-5)
        model.load_state_dict(ck["state"], strict=True)
        prediction, report = check(model, inputs, ev)
        validation = model(*(t[va] for t in inputs[:-1]))
        err = (
            (validation[:, 0].exp() - inputs[-1][va, 0].exp()).abs()
            if task == C3
            else (validation - inputs[-1][va]).abs()
        )
        np.testing.assert_allclose(float(err.nanmean()), value, rtol=2e-5, atol=1e-6)
        replayed = prediction.exp() if task == C3 else prediction
        np.testing.assert_allclose(replayed.numpy(), z[ev.numpy()], rtol=2e-5, atol=1e-6)
        checks.append(
            {
                "task": task,
                "fold": f,
                "best_epoch": best,
                "val_mae": value,
                "ids": len(ev),
                "max_abs_cpu_drift": float(abs(replayed.numpy() - z[ev.numpy()]).max()),
                "profiles": report["n"],
                "bad": report["bad"],
            }
        )
    assert (z > 0).all()
    if task == C3:
        np.testing.assert_allclose(z[:, 0], z[:, 1] / z[:, 2], rtol=5e-6, atol=0)
    else:
        assert (np.diff(z.reshape(len(z), 2, 3), axis=-1) >= 0).all()
    return z, checks


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    meta, pop, folds = membership()
    run = json.loads((DEST / "run.json").read_bytes())
    assert run["device"]["smi"].startswith("1,") and run["peak_reserved"] <= run["device"]["cap"]
    assert (
        run["total_params_including_both_readouts"]
        == run["encoder_and_pure_head"] + run[C3] + run[CH]
        <= 8000000
    )
    sources = {
        SOURCE / "best.pt": run["source_checkpoint"],
        DEST / "features.npz": run["features"],
        Q / "folds.json": run["folds"],
        Path(__file__).with_name("arch_fusion_core.py"): run["script"],
        OUT / "lj_c3.npz": run["lj_c3"],
        OUT / "core_arrays.npz": run["core_arrays"],
    }
    for p in (
        DEST / "run.json",
        SOURCE / "split.json",
        SOURCE / "fit.json",
        ROOT / "core.json",
        Path(__file__),
    ):
        sources[p] = digest(p)
    assert sources[SOURCE / "split.json"] == json.loads((SOURCE / "fit.json").read_bytes())["split_sha256"]
    seen = set().union(*json.loads((SOURCE / "split.json").read_bytes())["split"].values())
    assert seen.isdisjoint(pop["core"])
    for key in ("group", "sha256"):
        assert {h for c in seen for h in meta[c][key].split("|")}.isdisjoint(
            h for c in pop["core"] for h in meta[c][key].split("|")
        )
    with np.load(DEST / "features.npz") as d:
        assert list(d["ids"]) == pop["core"] and np.isfinite(d["features"]).all()
        latent = dict(zip(d["ids"], d["features"], strict=True))
    tables = {k: [] for k in ("core_12", "paired_48", "folds", "aligned", "replay", "henry")}
    for task in (C3, CH):
        ids, y, phys, origin = verified(task, pop, folds)
        sources.update({OUT / p: h for p, h in origin.items()})
        by_id = {c: f for f, part in enumerate(folds[task]) for c in part}
        fold = np.array([by_id[c] for c in ids])
        family = np.array([meta[c]["group"] for c in ids])
        z, checks = replay(task, ids, y, meta, pop, folds, latent, run, sources)
        tables["replay"].extend(checks)
        if task == C3:
            tables["henry"] = [
                {
                    "sample_id": c,
                    "fold": fold[i],
                    "selectivity": z[i, 0],
                    "k_c3h6": z[i, 1],
                    "k_c3h8": z[i, 2],
                }
                for i, c in enumerate(ids)
            ]
        names = columns(task)
        y = y[:, : len(names)]
        models = references(task, ids, y, fold, sources)
        models.update({m: v[:, : len(names)] for m, v in phys.items()})
        models[NAME] = z[:, : len(names)]
        assert tuple(models) == (*BASES, NAME)
        if task == CH:
            tables["violations"], tables["curve_details"] = physical(models, ids, family, fold)
            assert all(r["any_bad_ids"] == 0 for r in tables["violations"] if r["model"] == NAME)
        for i, j in zip(*np.where(np.isfinite(y)), strict=True):
            tables["aligned"].append(
                dict(
                    task=task,
                    sample_id=ids[i],
                    family=family[i],
                    fold=fold[i],
                    target=names[j],
                    truth=y[i, j],
                    **{m: v[i, j] for m, v in models.items()},
                )
            )
        w, _ = draws(family, fold, REPS, seed=RNG)
        for gas, cols in TASKS[task].items():
            t = y[:, cols]
            pred = {m: v[:, cols] for m, v in models.items()}
            np.testing.assert_allclose(score(t, pred[NAME]), recompute(t, pred[NAME]), rtol=1e-10, atol=1e-10)
            compare(task, gas, t, pred, w, fold, family, tables, bases=BASES, candidates=(NAME,))
    check_values(tables["core_12"], sources)
    tables["paired"] = tables.pop("paired_48")
    assert len(tables["paired"]) == 60 and len(tables["aligned"]) == 19298
    assert all(digest(p) == h for p, h in sources.items())
    summary = {}
    for ref in BASES:
        rows = [r for r in tables["paired"] if r["baseline"] == ref]
        summary[ref] = {
            "wins": sum(int(r["gain"] > 0) for r in rows),
            "lower_positive": sum(int(r["ci_low"] > 0) for r in rows),
            "mae_reduction_pct": {
                r["gas"]: 100 * r["gain"] / r["reference_score"] for r in rows if r["metric"] == "mae"
            },
            "exact_p": sorted({r["p_two_sided"] for r in rows}),
        }
    REVIEW.mkdir(exist_ok=True)
    for name, rows in tables.items():
        emit(REVIEW / (name + ".csv"), rows)
    (REVIEW / "inputs.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(sources.items())))
    write(
        REVIEW / "summary.json",
        {
            "comparisons": summary,
            "run": run,
            "scope": "Development OOF. Frozen hMOF encoder, seed 1 fold-local readouts. Phys ensemble uses 1/7/19, all other models seed 1. Same finite target mask and fold per sample. Strict raw curve checks plus Henry limit, capacity and zero intercept on a separate 11-pressure grid.",
            "metrics": "Positive gain favors unified. Pooled OOF, equal weight per pressure within gas. Top5 SSE sums the five largest squared errors. P95 RMSE includes ties. Paired 2000-draw marginal percentile 95% CIs resample whole families within fold, seed 4417. Five-fold exact two-sided signed-rank p cannot fall below 0.0625.",
        },
    )
    manifest(REVIEW)
    print(summary)


if __name__ == "__main__":
    main()
