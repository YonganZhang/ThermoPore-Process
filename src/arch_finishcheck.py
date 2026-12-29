"""CPU audit and paired family comparisons for the two completed ablation suites."""

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from arch_close import recompute, sha
from arch_data import OUT, membership
from arch_eval import KEYS, SEEDS, TASKS, ensemble, paired
from arch_stats import draws, paired_p, resample
from harness import emit, read
from q3data import C3, write
from q3metrics import CH, columns, partition

DEST = OUT / "close_affinity"
LOG = Path("./tmp/q34_arch_finish.log")
ABLATIONS = ("no_dir", "no_graph", "direct", "no_heat")
SIGN = np.array([1.0, -1.0, 1.0, 1.0])


def audit_run(pop, folds):
    base = OUT / "affinity_ablation"
    run = json.loads((base / "run.json").read_bytes())
    cfg = run["args"]
    assert cfg["affinity"] and tuple(cfg["modes"]) == ABLATIONS and tuple(cfg["seeds"]) == SEEDS
    for k, v in run["hashes"].items():
        assert sha(Path("src") / k) == v
    ids = {C3: pop[C3], CH: pop[CH], "independent": pop["full"]}
    parts = {task: [partition(folds[task], f) for f in range(5)] for task in (C3, CH)}
    parts["independent"] = [(pop["independent"], pop["val"], pop["test"])]
    parts["full"] = [(pop["full"], [], [])]
    checks = {(r["mode"], int(r["seed"]), r["task"]): r for r in read(OUT / "affinity_with_spb7/physics.csv")}

    def check(job):
        mode, seed, task = job
        root = base / mode / str(seed) / task
        paths = []
        rows = []
        offset = bad = n = 0
        if task != "full":
            paths.append(root / "oof.npz")
            with np.load(paths[-1]) as z:
                names = list(z["ids"])
                pred = z["pred"]
                y = z["y"]
            assert names == [i for _, _, ev in parts[task] for i in ev] and len(names) == len(set(names))
            assert np.isfinite(pred).all()
            if mode == "direct":
                with np.load(OUT / "ablation" / mode / str(seed) / task / "oof.npz") as old:
                    np.testing.assert_array_equal(old["ids"], names)
                    np.testing.assert_array_equal(old["pred"], pred)
        for i, split in enumerate(parts[task]):
            d = root / str(i)
            fit = json.loads((d / "fit.json").read_bytes())
            assert (fit["task"], fit["seed"], fit["mode"]) == (task, seed, mode)
            assert list(map(len, split)) == fit["sizes"]
            epochs, batch = (72, 96) if task in (C3, CH) else (44, 1024)
            assert fit["steps"] == epochs * ((len(split[0]) + batch - 1) // batch)
            assert fit["epoch"] == (epochs if task == "full" else min(fit["curve"], key=lambda r: r[2])[0])
            assert fit["params"] <= 12000000 and fit["peak_reserved"] <= run["gpu"]["cap"]
            ck = d / "best.pt"
            with zipfile.ZipFile(io.BytesIO(ck.read_bytes())) as archive:
                assert archive.testzip() is None
            paths.extend([ck, d / "fit.json"])
            if task != "full":
                paths.append(d / "pred.npz")
                end = offset + len(split[2])
                with np.load(paths[-1]) as data:
                    assert [ids[task][j] for j in data["idx"]] == split[2]
                    np.testing.assert_array_equal(data["z"], pred[offset:end])
                    np.testing.assert_array_equal(data["y"], y[offset:end])
                offset = end
                bad += fit["physics"]["bad"]
                n += fit["physics"]["n"]
            rows.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "task": task,
                    "fold": i,
                    "train": len(split[0]),
                    "val": len(split[1]),
                    "eval": len(split[2]),
                    "params": fit["params"],
                    "steps": fit["steps"],
                    "selected_epoch": fit["epoch"],
                }
            )
        if task != "full":
            row = checks[mode, seed, task]
            assert (n, bad) == (int(row["checks"]), int(row["bad"])) and offset == len(names)
            assert mode == "direct" or bad == 0
        return rows, paths

    tasks = [(mode, seed, task) for mode in ABLATIONS for seed in SEEDS for task in parts]
    with ThreadPoolExecutor(max_workers=6) as pool:
        audited = list(pool.map(check, tasks))
    rows = [r for block, _ in audited for r in block]
    assert len(rows) == 144
    emit(DEST / "checkpoints.csv", rows)
    return [base / "run.json", *[p for _, paths in audited for p in paths]]


def contribution(task, gas, recipe, js, y, models, w, fold):
    """Positive gains favor full. Resample the same families for all variants."""
    t = y[:, js]
    base = models["full"][:, js]
    boot = resample(t, base, w)
    actual = recompute(t, base)
    result = []
    for mode in ABLATIONS:
        z = models[mode][:, js]
        removed = recompute(t, z)
        gain = (removed - actual) * SIGN
        ci = np.quantile((resample(t, z, w) - boot) * SIGN, [0.025, 0.975], axis=0)
        seed_diff = []
        fold_diff = []
        for take in [np.ones(len(fold), bool)] + [fold == f for f in np.unique(fold)]:
            v = np.stack(
                [
                    (
                        recompute(t[take], models[f"{mode}_{s}"][take][:, js])
                        - recompute(t[take], models[f"full_{s}"][take][:, js])
                    )
                    * SIGN
                    for s in SEEDS
                ]
            )
            if take.all():
                seed_diff = v
            else:
                fold_diff.append(v.mean(0))
        for j, k in enumerate(KEYS):
            result.append(
                {
                    "recipe": recipe,
                    "task": task,
                    "gas": gas,
                    "removed": mode,
                    "metric": k,
                    "full": actual[j],
                    "ablated": removed[j],
                    "gain": gain[j],
                    "ci_low": ci[0, j],
                    "ci_high": ci[1, j],
                    "seed_wins": int((seed_diff[:, j] > 0).sum()),
                    "fold_p": paired_p(np.array(fold_diff)[:, j]) if fold_diff else None,
                }
            )
    return result


def suite(recipe, ablation, folder, pop, meta):
    d = OUT / folder
    per = read(d / "per_target.csv")
    macro = read(d / "macro.csv")
    phys = read(d / "physics.csv")
    assert (len(macro), len(per), len(phys)) == (168, 500, 48)
    ref = read(OUT / "close_spb7/paired.csv")
    uncertainty = read(d / "uncertainty.csv")
    assert len(uncertainty) == 80
    for r in ref:
        if r["candidate"] != recipe:
            continue
        (v,) = [
            a for a in uncertainty if a["baseline"] == r["reference"] + "_7" and a["metric"] == r["metric"]
        ]
        assert v["candidate"] == "full_7" and v["seed_count"] == "1"
        np.testing.assert_allclose(
            [float(v[k]) for k in ("gain", "ci_low", "ci_high")],
            [float(r[k]) for k in ("seed_mean_gain", "ci_low", "ci_high")],
            atol=1e-9,
        )
    contributions = []
    for task, groups in TASKS.items():
        data = np.load(d / f"{task}_joined.npz")
        ids = list(data["ids"])
        assert ids == pop[task if task in (C3, CH) else "test"]
        assert list(data["family"]) == [meta[c]["group"] for c in ids]
        y = data["y"]
        names = columns(task) if task != "mix" else [f"{g}_q_{p}" for g in ("Xe", "Kr") for p in (1, 5, 10)]
        models = {key: data[key] for key in ("lightgbm", "matched_tree")}
        if task == C3:
            for kind in ["spb_multi", "spb_single"]:
                models[kind + "_7"] = data[kind + "_7"]
        for mode in ["full"] if task == "mix" else ["full", *ABLATIONS]:
            predictions = []
            for seed in SEEDS:
                path = OUT / (recipe if mode == "full" else ablation) / mode / str(seed) / task / "oof.npz"
                if task == C3:
                    with np.load(path) as src:
                        index = {c: i for i, c in enumerate(src["ids"])}
                        v = src["pred"][[index[c] for c in ids]].astype(float)
                        np.testing.assert_allclose(src["y"][[index[c] for c in ids], 0], y[:, 0], rtol=1.0e-6)
                else:
                    v = paired(path, ids, y)
                predictions.append(v)
                models[f"{mode}_{seed}"] = v[:, : y.shape[1]]
            models[mode] = ensemble(task, predictions, mode)[:, : y.shape[1]]
        np.testing.assert_allclose(models["full"], data["pred"], atol=1.0e-9)
        w, _ = draws(data["family"], data["fold"], 2000)
        for gas, js in groups.items():
            for name, z in models.items():
                (row,) = [r for r in macro if (r["task"], r["gas"], r["model"]) == (task, gas, name)]
                np.testing.assert_allclose(
                    recompute(y[:, js], z[:, js]), [float(row[k]) for k in KEYS], atol=1e-9
                )
                for j in js:
                    (t,) = [
                        r
                        for r in per
                        if (r["task"], r["gas"], r["model"], r["target"]) == (task, gas, name, names[j])
                    ]
                    np.testing.assert_allclose(
                        recompute(y[:, [j]], z[:, [j]]), [float(t[k]) for k in KEYS], atol=1.0e-9
                    )
            if task != "mix":
                contributions.extend(contribution(task, gas, recipe, js, y, models, w, data["fold"]))
        data.close()
        print("checked", recipe, task, flush=True)
    assert len(contributions) == 112
    counts = []
    for mode in ("full", *ABLATIONS):
        for task in TASKS:
            rows = [r for r in phys if r["mode"] == mode and r["task"] == task]
            if not rows:
                assert task == "mix" and mode != "full"
                continue
            assert len(rows) == 3
            counts.append(
                {
                    "recipe": recipe,
                    "mode": mode,
                    "task": task,
                    "checks": sum(int(r["checks"]) for r in rows),
                    "bad": sum(int(r["bad"]) for r in rows),
                    "scope": rows[0]["scope"],
                }
            )
    return contributions, counts


def main():
    DEST.mkdir(exist_ok=True)
    event = json.loads(LOG.read_text().splitlines()[-1])
    assert (event["event"], event["status"], event["exit_code"]) == ("job_finished", "completed", 0)
    meta, pop, folds = membership()
    replay = json.loads((OUT / "replay.json").read_bytes())
    assert len(replay["items"]) == replay["models"] == 96 and replay["n"] == 130860
    expected = {
        (run, mode, seed, task)
        for run in ("ablation", "affinity_ablation", "transfer", "affinity")
        for mode in (ABLATIONS if run.endswith("ablation") else ["full"])
        for seed in SEEDS
        for task in TASKS
        if task != "mix" or mode == "full"
    }
    assert {(r["run"], r["mode"], r["seed"], r["task"]) for r in replay["items"]} == expected
    assert sum(r["rows"] for r in replay["items"]) == replay["n"]
    files = audit_run(pop, folds)
    print("verified", len(files), "new training files", flush=True)
    rows = []
    counts = []
    for spec in [
        ("transfer", "ablation", "with_spb7"),
        ("affinity", "affinity_ablation", "affinity_with_spb7"),
    ]:
        diff, rate = suite(*spec, pop, meta)
        rows.extend(diff)
        counts.extend(rate)
        files.extend(p for p in (OUT / spec[-1]).iterdir() if p.is_file())
    emit(DEST / "paired_ablation.csv", rows)
    emit(DEST / "physics.csv", counts)
    summary = []
    for recipe in ["transfer", "affinity"]:
        for mode in ABLATIONS:
            subset = [r for r in rows if r["recipe"] == recipe and r["removed"] == mode]
            summary.append(
                {
                    "recipe": recipe,
                    "removed": mode,
                    "comparisons": len(subset),
                    "full_wins": sum(int(r["gain"] > 0) for r in subset),
                    "positive_intervals": sum(int(r["ci_low"] > 0) for r in subset),
                    "negative_intervals": sum(int(r["ci_high"] < 0) for r in subset),
                    "mae_wins": sum(int(r["gain"] > 0) for r in subset if r["metric"] == "mae"),
                }
            )
    emit(DEST / "summary.csv", summary)
    write(
        DEST / "verified.json",
        {
            "job": "247fdeab-7eae-43bd-a1c8-ed33f5ad5623",
            "end": event["time"],
            "new_fits": 144,
            "new_oof": 36,
            "replayed": 96,
            "replay_rows": 130860,
            "new_replay_rows": sum(r["rows"] for r in replay["items"] if r["run"] == "affinity_ablation"),
            "macro_rows": 336,
            "target_rows": 1000,
            "intervals": len(rows),
            "bootstrap_reps": 2000,
            "ablation_tasks": [C3, CH, "independent"],
            "no_mixture_ablation": True,
            "direct_common_to_both": True,
        },
    )
    files.extend(
        [
            LOG,
            OUT / "replay.json",
            DEST / "paired_ablation.csv",
            DEST / "summary.csv",
            DEST / "physics.csv",
            DEST / "verified.json",
            DEST / "checkpoints.csv",
        ]
    )
    with ThreadPoolExecutor(max_workers=6) as pool:
        hashes = list(pool.map(sha, files))
    (DEST / "evidence.sha256").write_text(
        "".join(f"{digest}  {p}\n" for digest, p in zip(hashes, files, strict=True))
    )
    print("verified", len(files), summary)


if __name__ == "__main__":
    main()
