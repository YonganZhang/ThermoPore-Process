"""Read-only rechecks and supplementary export from a completed evaluation. No network inference."""

import csv
import operator
import os
from collections import defaultdict
from functools import lru_cache, reduce
from pathlib import Path

import numpy as np

from blind_freeze import H, O, X, digest, jsonfile


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def emit(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def inventory():
    table, _ = jsonfile(O / "benchmark_ids.json")
    schema = jsonfile(X / "schema.json")
    reports = jsonfile(X / "dedup.json")
    assert set(schema) == set(table)
    output = []
    for name, group in sorted(table.items()):
        labels = reduce(operator.iadd, group.values(), [])
        clean = {c.removesuffix(".0") if name == "zeolite" else c for c in labels}
        if name in reports:
            assert len(clean) == reports[name]["unique_ids"]
            reason = "grouped non-MOF transfer"
        elif name == "heat":
            reason = "heat capacity only, no sorption endpoint"
        elif name == "mechanical":
            reason = "MOF_net mechanical properties"
        elif name == "prestable":
            reason = (
                "framework stability and transport table outside named non-MOF classes"
            )
        else:
            reason = "MOF table"
        output.append(
            {
                "table": name,
                "source_rows": len(labels),
                "unique_ids": len(clean),
                "targets": "|".join(schema[name][1:]),
                "example_id": min(clean),
                "transfer": int(name in reports),
                "scope": reason,
            }
        )
    return output


@lru_cache(None)
def weights(groups):
    names, inv = np.unique(groups, return_inverse=True)
    n = len(names)
    bootstrap = (
        np.random.default_rng(4417)
        .multinomial(n, np.full(n, 1 / n), size=2000)[:, inv]
        .astype(float)
    )
    return bootstrap / bootstrap.sum(1, keepdims=True)


def rates(ds, panel, m, scope, ids, meta, variables):
    groups = tuple(meta[c] for c in ids)
    w = weights(groups)
    out = []
    for check, flags in variables.items():
        pct = 100 * np.mean(flags)
        lo, hi = np.percentile((w @ flags) * 100, [2.5, 97.5])
        out.append(
            {
                "dataset": ds,
                "panel": panel,
                "model": m,
                "scope": scope,
                "rule": check,
                "n": len(ids),
                "families": len(set(groups)),
                "bad": int(np.sum(flags)),
                "pct": pct,
                "low_pct": max(0, float(lo)),
                "high_pct": min(100, float(hi)),
                "draws": len(w),
            }
        )
    return out


def physics():
    meta = {r["id"]: r["group"] for r in rows(H / "ids.csv")}
    known = defaultdict(set)
    for r in rows(H / "truth.csv"):
        if r["truth"]:
            known[r["dataset"], r["task"].rsplit("_", 1)[0]].add(r["sample_id"])
    data = defaultdict(dict)
    exported = []
    for p in sorted((H / "predictions").glob("*/*/pred.csv")):
        model, domain = p.parent.name, p.parent.parent.name
        for r in rows(p):
            c, k = r["sample_id"], r["task"]
            assert k not in data[domain, model, c]
            data[domain, model, c][k] = float(r["prediction"])
            kind = model if model.startswith(("spb_multi", "lightgbm")) else r["kind"]
            exported.append(
                {
                    "dataset": domain,
                    "model": model,
                    "family": meta[c],
                    **r,
                    "kind": kind,
                    "source_kind": r["kind"],
                }
            )
    stats = []
    all_ids = {
        "hmof": sorted(c for c in meta if c.startswith("hMOF-")),
        "core": sorted(c for c in meta if not c.startswith("hMOF-")),
    }
    for r in rows(H / "violations.csv"):
        ds, panel, m, scope = (r[k] for k in ("dataset", "panel", "model", "scope"))
        names = (
            (["CO2_q", "N2_q"] if ds == "hmof" else ["CH4_loading", "N2_loading"])
            if panel == "joint"
            else [panel]
        )
        ids = (
            all_ids[ds]
            if scope == "all"
            else sorted(set.union(*(known[ds, k] for k in names)))
        )
        assert len(ids) == int(r["n"])
        neg, zero, desc = [np.zeros(len(ids), bool) for _ in range(3)]
        for name in names:
            columns = sorted(
                [k for k in data[ds, m, ids[0]] if k.startswith(name + "_")],
                key=lambda k: float(k.rsplit("_", 1)[1]),
            )
            assert len(columns) >= 2
            values = np.array([[data[ds, m, c][k] for k in columns] for c in ids])
            neg |= np.min(values, axis=1) < 0
            zero |= np.min(values, axis=1) <= 0
            desc |= np.any(values[:, 1:] < values[:, :-1], axis=1)
        rules = {
            "negative": neg,
            "nonpositive": zero,
            "decreasing": desc,
            "negative_or_decreasing": neg | desc,
            "bad": zero | desc,
        }
        for key, flag in rules.items():
            assert int(r[key]) == int(flag.sum()), (r, key)
        stats.extend(rates(ds, panel, m, scope, ids, meta, rules))
    for r in rows(H / "henry.csv"):
        m = r["model"]
        ids = all_ids["core"]
        y = [data["core", m, c] for c in ids]
        rules = {"nonpositive_S": np.array([v["S_inf"] <= 0 for v in y])}
        if int(r["testable"]):
            pair = [(v["S_inf"], v["C3H8_Henry_298K"], v["C3H6_Henry_298K"]) for v in y]
            rules["identity_bad"] = np.array(
                [
                    min(a, b, c) <= 0 or abs(a - b / c) > 1e-5 * abs(b / c)
                    for a, b, c in pair
                ]
            )
        for k, bad in rules.items():
            assert bad.sum() == int(r[k])
        stats.extend(rates("core", "C3_Henry", m, "all", ids, meta, rules))
    for r in rows(H / "heat_sign.csv"):
        m, p = r["model"], r["panel"]
        ids = all_ids["hmof"]
        v = np.array(
            [
                [v for k, v in data["hmof", m, c].items() if k.startswith(p + "_")]
                for c in ids
            ]
        )
        wrong = (v <= 0).any(1)
        assert np.sum(v <= 0) == int(r["nonpositive_points"]) and wrong.sum() == int(
            r["nonpositive_ids"]
        )
        stats.extend(rates("hmof", p, m, "all", ids, meta, {"nonpositive": wrong}))
    return exported, stats


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert (
        digest(Path("src/q33_snapshot.py"))
        == jsonfile(H / "adapter.json")["adapter_sha256"]
    )
    for folder in [H, X]:
        assert (
            digest(Path("tests/check_blind.py"))
            == jsonfile(folder / "verified.json")["verifier_sha256"]
        )
    columns = inventory()
    clean, rates_table = physics()
    for path, records in [
        (H / "predictions_long.csv", clean),
        (H / "physics_intervals.csv", rates_table),
        (X / "inventory.csv", columns),
    ]:
        emit(path, records)
        print(path.name, len(records))
