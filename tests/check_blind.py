"""Independent CPU verification from exported rows. Does not load any network or source outcome archive."""

import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from blind_freeze import LOCK, B, H, O, X, digest, jsonfile

METRICS = ["mae", "r2", "top5_sse", "p95_rmse"]
FROZEN = "ac41c5a64e5f146bc32fcf4851166123292afd15de2dcfe9d07fb1c5ebded821"
PRED = "c869f9e2955b71ad17607683ccdefd8bcf7ed4f24a370e3e778b38a94741e611"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def manifest(p, check=True):
    entries = {s: h for h, s in (r.split("  ", 1) for r in p.read_text().splitlines())}
    if check:
        for path, expected in entries.items():
            assert digest(Path(path)) == expected, path
    return entries


def provenance():
    frozen = jsonfile(H / "freeze.json")
    start = jsonfile(H / "opened.json")
    run = jsonfile(H / "inference.json")
    assert frozen["timestamp"] < run["time"] < start["timestamp"]
    assert digest(H / "frozen.sha256") == FROZEN == start["freeze_sha256"]
    assert digest(H / "predictions.sha256") == PRED == start["prediction_sha256"]
    assert digest(LOCK) == frozen["lock"]
    assert digest(H / "preopen_source.sha256") == start["sources_sha256"]
    for filename in [
        "preopen_source.sha256",
        "predictions.sha256",
        "opened.sha256",
        "partial.sha256",
    ]:
        manifest(H / filename)
    original = manifest(H / "frozen.sha256", check=False)
    assert len(original) == frozen["checkpoints"] + frozen["sources"]
    used = run["models"]
    with ThreadPoolExecutor(4) as ex:
        for name, h in zip(used, ex.map(digest, map(Path, used)), strict=True):
            assert original[name] == used[name] == h, name
    grid = jsonfile(H / "grid.json")
    for c, h in grid.items():
        assert digest(B / "grids" / (c + ".pkl")) == h
    meta = {r["id"]: r for r in read(H / "ids.csv")}
    assert set(meta) == set(grid) and len(meta) == 277
    blind_fam = {r["group"] for r in meta.values()}
    raw = {h for r in meta.values() for h in r["sha256"].split("|")}
    assert len(blind_fam) == 236
    seen = set()
    with (O / "splits.csv").open() as f:
        for r in csv.DictReader(f):
            if r["role"] == "blind":
                assert r == meta[r["id"]]
                seen.add(r["id"])
            else:
                assert r["id"] not in meta and r["group"] not in blind_fam
                assert not set(r["sha256"].split("|")).intersection(raw)
    assert seen == set(meta)
    for r in read(H / "overlap.csv"):
        assert not any(
            int(r[k]) for k in ("overlap_id", "overlap_family", "overlap_sha")
        )
    return meta, len(used)


def literal(y, z):
    # Expand the sample itself, sort the absolute errors, and recompute R2 by centering.
    if not y.size:
        return np.full((4, z.shape[1]), np.nan)
    e = np.sort(np.abs(z - y[:, None]), axis=0)
    r2 = (
        1 - (e**2).sum(0) / ((y - y.mean()) ** 2).sum()
        if y.max() != y.min()
        else np.full(z.shape[1], np.nan)
    )
    cut = np.quantile(e, 0.95, axis=0)
    tail = e >= cut
    return np.vstack(
        (
            e.mean(0),
            r2,
            (e[-5:] ** 2).sum(0),
            np.sqrt(((e**2) * tail).sum(0) / tail.sum(0)),
        )
    )


def verify_interval(row, v):
    ok = np.isfinite(v[1:])
    assert int(row["draws"]) == 2000 and ok.sum() == int(row["valid_draws"])
    q = np.quantile(v[1:][ok], [0.025, 0.975])
    expected = np.array(
        [float(row[k]) for k in ("value" if "value" in row else "gain", "low", "high")]
    )
    np.testing.assert_allclose(
        [v[0], *q], expected, rtol=5e-7, atol=2e-8, err_msg=str(row)
    )


def intervals(meta, predictions):
    truth = {}
    for r in read(H / "truth.csv"):
        c = r["sample_id"]
        assert meta[c]["group"] == r["family"]
        if r["truth"]:
            assert (c, r["task"]) not in truth
            truth[c, r["task"]] = float(r["truth"])
    panels = defaultdict(list)
    seen = set()
    for r in read(H / "aligned.csv"):
        c, task, m, ds = (r[k] for k in ("sample_id", "task", "model", "dataset"))
        assert truth[c, task] == float(r["truth"])
        assert predictions[ds, m][c, task] == float(r["prediction"])
        assert meta[c]["group"] == r["family"] and (c, task, m) not in seen
        seen.add((c, task, m))
        panels[ds, r["panel"]].append(r)
    assert {
        (c, k, m)
        for (_, m), data in predictions.items()
        for c, k in data
        if (c, k) in truth
    } == seen
    scores = {}
    for (ds, panel), rows in panels.items():
        ids = sorted({r["sample_id"] for r in rows})
        models = sorted({r["model"] for r in rows})
        keys = list(dict.fromkeys(r["task"] for r in rows))
        fam = sorted({meta[c]["group"] for c in ids})
        idx = [fam.index(meta[c]["group"]) for c in ids]
        n = len(fam)
        draws = np.random.default_rng(4417).multinomial(n, np.full(n, 1 / n), size=2000)
        samples = [np.arange(len(ids))] + [
            np.repeat(np.arange(len(ids)), w[idx]) for w in draws
        ]
        terms = []
        for k in keys:
            y = np.array([truth.get((c, k), np.nan) for c in ids])
            z = np.array([[predictions[ds, m][c, k] for m in models] for c in ids])
            values = []
            for sample in samples:
                ii = sample[np.isfinite(y[sample])]
                values.append(literal(y[ii], z[ii]))
            terms.append(np.stack(values))
        for k, values in zip(
            [*keys, "macro"], [*terms, np.mean(terms, 0)], strict=True
        ):
            for j, m in enumerate(models):
                for a, name in enumerate(METRICS):
                    scores[ds, panel, k, m, name] = values[:, a, j]
    table = read(H / "metrics.csv")
    pairs = read(H / "paired.csv")
    assert len(scores) == len(table) == 904 and len(pairs) == 1884

    def series(r, name):
        return scores[r["dataset"], r["panel"], r["target"], r[name], r["metric"]]

    for row in table:
        verify_interval(row, series(row, "model"))
    for row in pairs:
        sign = 1 if row["metric"] == "r2" else -1
        verify_interval(
            row, sign * (series(row, "candidate") - series(row, "reference"))
        )
    return {
        "finite_labels": len(truth),
        "aligned": len(seen),
        "panels": len(panels),
        "metrics": len(table),
        "paired": len(pairs),
        "literal_bootstrap_per_panel": 2000,
    }


def archives(predictions):
    root = H / "predictions"
    checked = set()
    for file in root.glob("*.npz"):
        with np.load(file) as d:
            ids = d["ids"]
            name = file.stem
            domain = "hmof" if len(ids) == 12 else "core"

            def compare(model, keys, z, sites=False, domain=domain, ids=ids):
                out = predictions[domain, model]
                assert len(out) == len(ids) * len(keys)
                values = np.array([[out[c, k] for k in keys] for c in ids])
                np.testing.assert_allclose(
                    z, values, rtol=1e-5 if sites else 1e-12, atol=5e-6 if sites else 0
                )
                checked.add((domain, model))

            if "sites" in d:
                a, b, h = d["sites"].astype(float)
                assert np.all(a > 0) and np.all(b > 0) and np.all(h > 0)
                keys, z = [], []
                for kind in ["q", "heat"]:
                    for j, (gas, ps) in enumerate(
                        [("CO2", [0.01, 0.05, 0.1, 0.5, 2.5]), ("N2", [0.09, 0.9])]
                    ):
                        slope = (a[:, j] * b[:, j]).sum(1)
                        for p in [0, 1e-13, *ps]:
                            t = b[:, j] * p
                            q = (a[:, j] * t / (1 + t)).sum(1)
                            w = a[:, j] * b[:, j] / (1 + t) ** 2
                            if p == 0:
                                assert np.all(q == 0)
                            elif p == 1e-13:
                                np.testing.assert_allclose(
                                    q / p, slope, rtol=1e-5, atol=1e-10
                                )
                            else:
                                keys.append(f"{gas}_{kind}_{p:g}")
                                z.append(
                                    q
                                    if kind == "q"
                                    else (w * h[:, j]).sum(1) / w.sum(1)
                                )
                compare(name.removesuffix("_sites"), keys, np.stack(z, 1), True)
            elif "raw" in d:
                model = name.split("_", 1)[1]
                z = d["raw"].mean(0)
                if name.startswith("c3"):
                    model += "_c3"
                    z = np.exp(z)
                compare(model, d["keys"], z)
            else:
                for ensemble in [False, True]:
                    a = d["member"] if ensemble else d["member"][:1]
                    a = a.reshape(-1, len(ids), a.shape[-1])
                    model = name.replace("_core", "").removesuffix("_c3") + (
                        "_ensemble" if ensemble else ""
                    )
                    if name.endswith("_c3"):
                        model += "_c3"
                        k = np.exp(np.log(a[:, :, 1:]).mean(0))
                        z = np.column_stack([k[:, 0] / k[:, 1], k])
                    else:
                        z = a.mean(0, dtype=float)
                    compare(model, d["keys"], z)
    assert set(predictions) - checked == {("hmof", "phys_4996")}
    return len(checked)


def blind():
    meta, used = provenance()
    predictions = {}
    for p in (H / "predictions").glob("*/*/pred.csv"):
        domain, model = p.parent.parent.name, p.parent.name
        data = read(p)
        records = {(r["sample_id"], r["task"]): float(r["prediction"]) for r in data}
        assert len(records) == len(data) and np.isfinite(list(records.values())).all()
        assert {i for i, _ in records} == {
            c for c in meta if c.startswith("hMOF-") == (domain == "hmof")
        }
        predictions[domain, model] = records
    assert len(predictions) == 19
    count = archives(predictions)
    out = intervals(meta, predictions)
    return dict(
        out,
        frozen=FROZEN,
        predictions=PRED,
        used_files=used,
        raw_files=len(predictions),
        independently_assembled=count,
        csv_only="phys_4996",
        ids=len(meta),
        families=236,
        grids=277,
        registered_overlap=0,
        caveat="SpbNet external foundation pretraining membership is unknown.",
    )


def cross():
    aliases = read(X / "aliases.csv")
    registry = {r["key"]: r for r in read(X / "folds.csv")}
    assert len(registry) == len({r["sha256"] for r in registry.values()}) == 20899
    bound = {}
    for row in aliases:
        r = registry[row["canonical"]]
        for key in ["fold", "group", "sha256", "dataset"]:
            assert row[key] == r[key]
        for key in ["group", "normalized_id", "sha256", "proxy"]:
            value = (row["dataset"], row[key]) if key == "proxy" else row[key]
            assert bound.setdefault((key, value), row["fold"]) == row["fold"]
    metrics = read(X / "metrics.csv")
    models = ["unified", "lightgbm", "lightgbm_lj"]
    panels = defaultdict(list)
    for r in read(X / "aligned.csv"):
        base = registry[r["key"]]
        assert (
            r["family"] == base["group"]
            and r["fold"] == base["fold"]
            and r["dataset"] == base["dataset"]
        )
        if r["truth"]:
            panels[r["dataset"], r["target"]].append(
                [float(r[k]) for k in ("truth", *models)]
            )
    scores = {}
    for (ds, k), data in panels.items():
        a = np.array(data)
        v = literal(a[:, 0], a[:, 1:])
        for j, m in enumerate(models):
            for i, name in enumerate(METRICS):
                scores[ds, k, m, name] = v[i, j]

    def score(r, m):
        return scores[r["dataset"], r["target"], r[m], r["metric"]]

    for r in metrics:
        np.testing.assert_allclose(
            float(r["value"]), score(r, "model"), rtol=1e-8, atol=1e-10
        )
    pairs = read(X / "paired.csv")
    for r in pairs:
        gain = (score(r, "candidate") - score(r, "reference")) * (
            1 if r["metric"] == "r2" else -1
        )
        np.testing.assert_allclose(float(r["gain"]), gain, rtol=1e-8, atol=1e-10)
    replay = read(X / "replay.csv")
    assert len(replay) == 45 and len(metrics) == 96 and len(pairs) == 64
    assert all(int(r["analytical_bad"]) == 0 for r in replay if r["model"] == "unified")
    assert all(
        int(r["bad"]) == 0
        for r in read(X / "violations.csv")
        if r["model"] == "unified"
    )
    return {
        "unique_hashes": len(registry),
        "ids": len(aliases),
        "crossfold_overlap": 0,
        "folds_replayed": len(replay),
        "replay_max_abs_error": max(float(r["max_abs_replay_error"]) for r in replay),
        "metrics": len(metrics),
        "paired": len(pairs),
        "frozen": FROZEN,
        "wins": {
            m: sum(float(r["gain"]) > 0 for r in pairs if r["reference"] == m)
            for m in models[1:]
        },
    }


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    for key, run, folder in [("blind", blind, H), ("cross", cross, X)]:
        if key in sys.argv[1:]:
            result = run()
            result["verifier_sha256"] = hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest()
            print(json.dumps(result))
            if "--save" in sys.argv:
                with (folder / "verified.json").open("x") as f:
                    json.dump(result, f, sort_keys=True, indent=2)
