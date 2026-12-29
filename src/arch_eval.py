"""Independent ID joins, physical-unit metrics, family resampling, no plots."""

import argparse
import json
import math

import numpy as np

from arch_arrays import get
from arch_data import OUT, membership
from harness import emit, read
from q3data import C3, O, Q, write
from q3metrics import CH, columns, metrics

KEYS = ("mae", "r2", "top5_sse", "p95_rmse")
TASKS = {
    C3: {"C3": [0]},
    CH: {"CH4": [0, 1, 2], "N2": [3, 4, 5]},
    "independent": {"CO2": range(5), "CH4": range(5, 10), "N2": [10, 11], "H2": [12, 13]},
    "mix": {"Xe": [0, 1, 2], "Kr": [3, 4, 5]},
}
SEEDS = (1, 7, 19)


def score(y, z):
    scores = []
    for true, pred in zip(y.T, z.T, strict=True):
        m = np.isfinite(true)
        met = metrics(true[m], pred[m])
        scores.append([met[k] for k in KEYS])
    return np.mean(scores, 0)


def paired(src, ids, y):
    with np.load(src) as f:
        row = {k: i for i, k in enumerate(f["ids"])}
        assert len(row) == len(f["ids"]) == len(ids) and set(row) == set(ids)
        ii = [row[k] for k in ids]
        z = f["pred"][ii, : y.shape[1]].astype(float)
        assert np.allclose(f["y"][ii, : y.shape[1]], y, rtol=1.0e-6, atol=1.0e-7, equal_nan=True)
        assert z.shape == y.shape and np.isfinite(z).all()
        return z


def original(task, ids, y, folds, kind="lightgbm"):
    if task not in (C3, CH):
        return paired(OUT / (task + "_tree.npz"), ids, y)
    col = columns(task)
    index = {c: i for i, c in enumerate(ids)}
    out = np.full_like(y, np.nan)
    for f, group in enumerate(folds[task]):
        for r in read(Q / "runs" / task / str(f) / kind / "pred.csv"):
            c = r["sample_id"]
            j = col.index(r["task"])
            i = index[c]
            assert c in group and int(r["fold"]) == f and int(r["seed"]) == 1 and r["kind"] == kind
            assert np.isnan(out[i, j]) and math.isclose(y[i, j], float(r["truth"]), rel_tol=1.0e-6)
            out[i, j] = float(r["prediction"])
    assert np.array_equal(np.isfinite(out), np.isfinite(y))
    return out


def ensemble(task, zs, mode):
    if task == C3 and mode != "direct":
        lk = np.log(np.array(zs)[:, :, 1:]).mean(0)
        return np.exp(np.c_[lk[:, 0] - lk[:, 1], lk])
    return np.mean(zs, 0)


def evaluate(name, modes, recipe="transfer", ablation="ablation"):
    meta, pop, folds = membership()
    directory = OUT / name
    directory.mkdir(exist_ok=True)
    summary = []
    per_target = []
    comp = []
    phys = []
    pilot = []
    for task, groups in TASKS.items():
        target_names = (
            columns(task) if task != "mix" else [f"{g}_q_{p}" for g in ("Xe", "Kr") for p in (1, 5, 10)]
        )
        names, arr = get(task, pop)
        ids = pop["test"] if task not in (C3, CH) else names
        width = sum(map(len, groups.values()))
        index = {c: i for i, c in enumerate(names)}
        y = arr[-1][[index[c] for c in ids]].astype(float)
        if task == C3:
            y = np.exp(y)
        if task == "independent":
            y = y[:, :14]
        comp_y = y[:, :width]
        refs = {"lightgbm": original(task, ids, comp_y, folds)}
        more = OUT / (task + "_matched.npz")
        if more.exists():
            refs["matched_tree"] = paired(more, ids, comp_y)
        if task in (C3, CH):
            for kind in ["spb_single", "spb_multi", "pore"]:
                if (Q / "runs" / task / (kind + ".json")).is_file():
                    refs[kind + "_1"] = original(task, ids, comp_y, folds, kind)
                alt = OUT / "spb7" / kind / "oof.npz"
                if task == C3 and alt.exists():
                    refs[kind + "_7"] = paired(alt, ids, comp_y)
        family = np.array([meta[c]["group"] for c in ids])
        fold_id = {c: f for f, fold in enumerate(folds.get(task, [ids])) for c in fold}
        ix = np.array([fold_id[c] for c in ids])
        preds = {}
        for mode in modes:
            if task == "mix" and mode != "full":
                continue
            root = OUT / (recipe if mode == "full" else ablation) / mode
            seeds = []
            for seed in SEEDS:
                run = root / str(seed) / task
                z = paired(run / "oof.npz", ids, y)
                seeds.append(z)
                preds[f"{mode}_{seed}"] = z[:, :width]
                checks = [json.loads((run / str(i) / "fit.json").read_bytes()) for i in sorted(set(ix))]
                assert all(c["seed"] == seed and c["mode"] == mode and c["task"] == task for c in checks)
                phys.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "task": task,
                        "checks": sum(c["physics"]["n"] for c in checks),
                        "bad": sum(c["physics"]["bad"] for c in checks),
                        "scope": checks[0]["physics"]["scope"],
                        "params": checks[0]["params"],
                        "seconds": sum(c["seconds"] for c in checks),
                    }
                )
            z = ensemble(task, seeds, mode)
            if task == C3 and mode != "direct":
                assert np.allclose(z[:, 0], z[:, 1] / z[:, 2], rtol=1.0e-10)
            preds[mode] = z[:, :width]
            if mode == "full":
                np.savez(
                    directory / (task + "_joined.npz"),
                    ids=ids,
                    family=family,
                    fold=ix,
                    y=comp_y,
                    pred=z[:, :width],
                    seeds=np.stack(seeds)[:, :, :width],
                    **refs,
                )
                if task == C3:
                    for f in (0, 1):
                        for kind in ["spb_single", "spb_multi", "pore"]:
                            b = O / "runs/B" / f"7-{f}" / kind
                            test = folds[task][f]
                            for filename, col in [("pred.csv", "prediction"), ("truth.csv", "truth")]:
                                rows = read(b / filename)
                                assert [r["sample_id"] for r in rows] == test and all(
                                    int(r["seed"]) == 7 for r in rows
                                )
                                if col == "prediction":
                                    v = np.array([float(r[col]) for r in rows])
                                else:
                                    assert np.allclose(
                                        y[ix == f, 0], [float(r[col]) for r in rows], rtol=1.0e-6
                                    )
                            for label, values in [(kind, v), ("full_7", seeds[1][ix == f, 0])]:
                                pilot.append(
                                    dict(
                                        fold=f, comparator=kind, model=label, **metrics(y[ix == f, 0], values)
                                    )
                                )
        for gas, js in groups.items():
            res = {}
            for label, z in {**refs, **preds}.items():
                met = score(comp_y[:, js], z[:, js])
                res[label] = met
                for j in js:
                    m = np.isfinite(comp_y[:, j])
                    per_target.append(
                        dict(
                            task=task,
                            gas=gas,
                            model=label,
                            target=target_names[j],
                            **metrics(comp_y[m, j], z[m, j]),
                        )
                    )
                summary.append(
                    dict(
                        task=task,
                        gas=gas,
                        model=label,
                        n=len(ids),
                        families=len(set(family)),
                        **dict(zip(KEYS, met)),
                    )
                )
            for label in refs:
                # A single-seed neural reference is compared at the same seed.
                model = "full"
                if label.startswith(("spb_single_", "spb_multi_", "pore_")):
                    model = "full_" + label.rsplit("_", 1)[1]
                improvement = (res[label] - res[model]) * np.array([1, -1, 1, 1])
                row = dict(
                    task=task,
                    gas=gas,
                    comparator=label,
                    candidate=model,
                    wins=int((improvement > 0).sum()),
                    **dict(zip(KEYS, improvement)),
                )
                print(row)
                comp.append(row)
    for filename, values in [("macro", summary), ("gains", comp), ("physics", phys), ("pilot_pairs", pilot)]:
        emit(directory / (filename + ".csv"), values)
    emit(directory / "per_target.csv", per_target)
    write(directory / "summary.json", {"results": summary, "gains": comp, "physics": phys})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--all", action="store_true")
    p.add_argument("--recipe", default="transfer")
    p.add_argument("--ablation", default="ablation")
    args = p.parse_args()
    evaluate(
        args.name,
        ["full", "no_dir", "no_graph", "direct", "no_heat"] if args.all else ["full"],
        args.recipe,
        args.ablation,
    )
