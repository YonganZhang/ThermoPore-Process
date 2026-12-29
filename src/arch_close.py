"""Verify the 21 terminal Q3.4 jobs in batch ac9b00550c3a9741ce94fe5f on CPU."""

import ast
import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

from arch_data import OUT, membership
from arch_eval import KEYS, TASKS, paired
from harness import emit, read
from q3data import C3, Q, write
from q3metrics import CH, partition

DEST = OUT / "close_21"
LOGS = Path("./tmp")
JOBS = {
    "probe": "probe.json",
    "early": "probe.json",
    "mix": "mixture_audit.json",
    "pack": "packed",
    "lj": "lj_full.json",
    "tree": "independent_tree.npz",
    "arrays": "full_arrays.npz",
    "scratch": "scratch/run.json",
    "transfer": "transfer/run.json",
    "tests": "close_21/tests.log",
    "stats": "interim/uncertainty.csv",
    "ablation": "ablation/run.json",
    "evidence": "audit/uncertainty.csv",
    "matched": "analytic.json",
    "pressure": "mixture_pressure.json",
    "recheck": "close_21/tests.log",
    "affinity": "affinity/run.json",
    "review": "primary/uncertainty.csv",
    "replay": "close_21/replay.json",
    "deliver": "affinity_checked/per_target.csv",
    "panel": "co2_small_7/curves.csv",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def readjson(path):
    return json.loads(path.read_bytes())


def jobs():
    records = []
    logs = {}
    for label, artifact in JOBS.items():
        path = LOGS / f"q34_arch_{label}.log"
        log = path.read_text()
        logs[label] = log
        events = [json.loads(line) for line in log.splitlines() if line.startswith('{"time":')]
        assert [e["event"] for e in events] == [
            "job_launching",
            "attempt_started",
            "attempt_finished",
            "job_finished",
        ]
        end = events[-1]
        assert events[-2]["exit_code"] == end["exit_code"] == int(label == "probe")
        assert end["status"] == ("failed" if label == "probe" else "completed")
        assert (OUT / artifact).exists()
        records.append(
            {
                "job": label,
                "exit_code": end["exit_code"],
                "status": end["status"],
                "disposition": "superseded_by_early" if label == "probe" else "verified",
                "launched": events[0]["time"],
                "ended": end["time"],
                "log": str(path),
                "log_sha256": sha(path),
                "artifact": str(OUT / artifact),
            }
        )
    assert len(records) == 21
    assert "TypeError: object of type 'slice' has no len()" in logs["probe"]
    complete = ast.literal_eval(
        next(s for s in logs["early"].splitlines() if s.startswith("{'gpu'") and "combined" in s)
    )
    assert complete == readjson(OUT / "probe.json")
    assert (complete["train_n"], complete["val_n"], complete["validation_fold"]) == (649, 217, 2)
    assert all(complete[k]["n"] == 217 for k in ("geometry", "frozen", "combined"))
    assert "5 passed" in logs["tests"] and "8 passed" in logs["recheck"]
    assert "False (6, 256) ok" in logs["recheck"] and "True (4, 256) ok" in logs["recheck"]
    assert "verified 60 78996" in logs["replay"]
    assert "13 passed" in (DEST / "tests.log").read_text()
    return sorted(records, key=lambda r: r["launched"])


def inventory(pop):
    files = []
    shards = readjson(Q / "index.json")["shards"]
    assert len(shards) == 537
    for group in ["core", "full"]:
        ids = []
        for shard in shards:
            if not shard["file"].startswith(group + "-"):
                continue
            path = OUT / "packed" / shard["file"]
            with path.open("rb") as f:
                item = pickle.load(f)
            assert len(item[0]) == shard["n"]
            ids.extend(item[0])
            files.append(path)
        assert ids == pop[group]
        src = OUT / (group + "_arrays.npz")
        with np.load(src) as data:
            assert list(data["ids"]) == ids
            for k, shape in (("x", (171,)), ("n", (12, 23)), ("e", (12, 12))):
                v = data[k]
                assert v.shape == (len(ids), *shape) and np.isfinite(v).all()
            assert data["y"].shape == (len(ids), 9 if group == "core" else 34)
        files.append(src)
    for group, key in [("core", "core"), ("full", "full"), ("c3", C3)]:
        path = OUT / f"lj_{group}.npz"
        log = readjson(path.with_suffix(".json"))
        assert (
            log["n"] == len(pop[key])
            and log["sha"] == sha(path)
            and log["source"] == sha(Path("src/arch_lj.cu"))
        )
        with np.load(path) as data:
            assert list(data["ids"]) == pop[key] and np.isfinite(data["x"]).all()
        files.extend([path, path.with_suffix(".json")])
    return files


def fits(pop, folds):
    files = []
    summary = {}
    for run, total in (("scratch", 10), ("transfer", 39), ("ablation", 144), ("affinity", 39)):
        root = OUT / run
        config = readjson(root / "run.json")["args"]
        files.append(root / "run.json")
        count = 0
        for mode in config["modes"]:
            for seed in config["seeds"]:
                tasks = [C3, CH] if run == "scratch" else ["full", C3, CH, "independent"]
                if run in ("transfer", "affinity"):
                    tasks.append("mix")
                for task in tasks:
                    base = root / mode / str(seed) / task
                    splits = (
                        [partition(folds[task], i) for i in range(5)]
                        if task in folds
                        else [(pop["full"], [], [])]
                        if task == "full"
                        else [(pop["independent"], pop["val"], pop["test"])]
                    )
                    if task != "full":
                        ids = pop[task] if task in folds else pop["full"]
                        oof = np.load(base / "oof.npz")
                        names = list(oof["ids"])
                        expected = [c for _, _, evaluation in splits for c in evaluation]
                        assert names == expected and len(set(names)) == len(names)
                        files.append(base / "oof.npz")
                    offset = 0
                    for j, split in enumerate(splits):
                        d = base / str(j)
                        fit = readjson(d / "fit.json")
                        assert (fit["seed"], fit["task"], fit["mode"]) == (seed, task, mode)
                        assert fit["sizes"] == list(map(len, split)) and 0 < fit["params"] <= 12_000_000
                        assert fit["steps"] > 0 and fit["peak_reserved"] <= 32 * 2**30
                        with zipfile.ZipFile(d / "best.pt") as z:
                            assert z.testzip() is None
                        files.extend([d / "fit.json", d / "best.pt"])
                        count += 1
                        if task == "full":
                            continue
                        if mode != "direct":
                            assert fit["physics"]["bad"] == 0
                        end = offset + len(split[2])
                        with np.load(d / "pred.npz") as a:
                            assert [ids[i] for i in a["idx"]] == split[2]
                            assert np.isfinite(a["z"]).all()
                            np.testing.assert_array_equal(a["z"], oof["pred"][offset:end])
                            np.testing.assert_array_equal(a["y"], oof["y"][offset:end])
                        files.append(d / "pred.npz")
                        offset = end
                    if task != "full":
                        assert len(names) == offset
                        oof.close()
        assert count == total
        summary[run] = count
    return summary, files


def recompute(y, z):
    reports = []
    for truth, pred in zip(y.T, z.T, strict=True):
        valid = np.isfinite(truth)
        t = truth[valid].astype(float)
        e = abs(pred[valid].astype(float) - t)
        reports.append(
            [
                e.mean(),
                1 - np.sum(e**2) / np.sum((t - t.mean()) ** 2),
                np.sum(np.sort(e)[-5:] ** 2),
                np.sqrt(np.mean(e[e >= np.percentile(e, 95)] ** 2)),
            ]
        )
    return np.mean(reports, axis=0)


def exports(meta, pop):
    summary = {}
    files = []
    for name in ["base_checked", "affinity_checked"]:
        d = OUT / name
        gains = read(d / "gains.csv")
        uncertainty = read(d / "uncertainty.csv")
        assert len(gains) == 18 and len(uncertainty) == 72
        assert all(
            int(row["reps"]) == 2000 and float(row["ci_low"]) <= float(row["ci_high"]) for row in uncertainty
        )
        physics = [r for r in read(d / "physics.csv") if r["mode"] == "full"]
        assert sum(int(r["checks"]) for r in physics) == 28332 and sum(int(r["bad"]) for r in physics) == 0
        for task, groups in TASKS.items():
            data = np.load(d / (task + "_joined.npz"))
            ids = list(data["ids"])
            assert ids == pop[task if task in (C3, CH) else "test"]
            assert list(data["family"]) == [meta[c]["group"] for c in ids]
            for ref in ["matched_tree", "lightgbm"]:
                if ref == "matched_tree" or task not in (C3, CH):
                    path = OUT / (task + ("_matched.npz" if ref == "matched_tree" else "_tree.npz"))
                    np.testing.assert_array_equal(paired(path, ids, data["y"]), data[ref])
                    files.append(path)
                for gas, js in groups.items():
                    y = data["y"][:, js]
                    delta = (recompute(y, data[ref][:, js]) - recompute(y, data["pred"][:, js])) * [
                        1,
                        -1,
                        1,
                        1,
                    ]
                    (row,) = [
                        r for r in gains if r["gas"] == gas and r["task"] == task and r["comparator"] == ref
                    ]
                    assert int(row["wins"]) == int((delta > 0).sum())
                    np.testing.assert_allclose(delta, [float(row[k]) for k in KEYS], atol=1e-9)
                    for k, v in zip(KEYS, delta, strict=True):
                        (ci,) = [
                            r
                            for r in uncertainty
                            if r["task"] == task
                            and r["baseline"] == ref
                            and r["gas"] == gas
                            and r["metric"] == k
                        ]
                        np.testing.assert_allclose(v, float(ci["gain"]), atol=1e-9)
            data.close()
        summary[name] = {
            ref: sum(int(r["wins"]) for r in gains if r["comparator"] == ref)
            for ref in ["lightgbm", "matched_tree"]
        }
        files.extend(p for p in d.iterdir() if p.is_file())
        for old in ["interim", "audit", "primary"] if name == "base_checked" else ["alternate"]:
            for key, cols in [
                ("macro", ["task", "gas", "model"]),
                ("uncertainty", ["task", "gas", "metric", "baseline"]),
            ]:
                path = OUT / old / (key + ".csv")
                files.append(path)
                new = {tuple(r[k] for k in cols): r for r in read(d / path.name)}
                for row in read(path):
                    current = new[tuple(row[k] for k in cols)]
                    for k in KEYS if key == "macro" else ("gain", "ci_low", "ci_high"):
                        np.testing.assert_allclose(float(row[k]), float(current[k]), atol=1e-9)
    return summary, files


def main():
    DEST.mkdir(exist_ok=True)
    replay = DEST / "replay.json"
    if not replay.exists():
        replay.write_bytes((OUT / "replay.json").read_bytes())
    v = readjson(replay)
    assert len(v["items"]) == v["models"] == 60 and sum(r["rows"] for r in v["items"]) == v["n"] == 78996
    records = jobs()
    meta, pop, folds = membership()
    files = inventory(pop)
    print("verified membership and features")
    models, extra = fits(pop, folds)
    files.extend(extra)
    print("verified checkpoints", models)
    wins, extra = exports(meta, pop)
    files.extend(extra)
    mix = readjson(OUT / "mixture_pressure.json")
    assert mix["feed"] == [0.2, 0.8] and mix["temperature"] == 273 and mix["pressure_bar"] == [1, 5, 10]
    assert mix["henry"]["paired"] == 1248 and mix["henry"]["above_0055"] == 0
    for group, n in [("clean_nonblind", 133873), ("raw_nonblind", 137398)]:
        assert mix[group]["complete"] == n and mix[group].pop("interp_5bar")["n"] == n
    assert mix == readjson(OUT / "mixture_audit.json")
    panel = OUT / "co2_small_7"
    assert readjson(panel / "run.json")["sha256"] == sha(panel / "best.pt")
    assert len(read(panel / "curves.csv")) == 1000
    with np.load(panel / "aligned.npz") as data:
        assert list(data["ids"]) == pop["test"]
        for k in ("pred", "spb_multi", "lightgbm"):
            (ref,) = [
                r
                for r in read(panel / "macro.csv")
                if r["scope"] == "all5" and r["model"] == ("affinity_7" if k == "pred" else k)
            ]
            np.testing.assert_allclose(
                recompute(data["y"], data[k]), [float(ref[j]) for j in KEYS], atol=1e-8
            )
    files.extend(p for p in panel.iterdir() if p.is_file())
    files.extend(
        [
            OUT / x
            for x in (
                "probe.json",
                "mixture_audit.json",
                "mixture_pressure.json",
                "analytic.json",
                "analytic.npz",
                "hmof_geometry.npz",
            )
        ]
    )
    emit(DEST / "jobs.csv", records)
    summary = {
        "batch": "ac9b00550c3a9741ce94fe5f",
        "completed": 20,
        "failed": 1,
        "unresolved": 0,
        "recovered": {"probe": "early"},
        "fits": models,
        "wins": wins,
        "physics_per_recipe": {"bad": 0, "checked": 28332},
        "replay_models": v["models"],
        "replay_rows": v["n"],
        "outside_batch": ["spb7", "finish", "seeds"],
    }
    write(DEST / "verified.json", summary)
    files.extend([replay, DEST / "tests.log", DEST / "jobs.csv", DEST / "verified.json"])
    paths = sorted(set(files))
    (DEST / "evidence.sha256").write_text("".join(f"{sha(p)}  {p}\n" for p in paths))
    print(summary, len(paths))


if __name__ == "__main__":
    main()
