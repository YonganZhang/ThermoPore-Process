"""CPU only. Recompute raw metrics, independent site checks, and publish verified 4B inputs."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from arch_close import recompute
from arch_coal import COLUMNS, NAMES, PARTS
from arch_coal import DEST as ORIGINAL
from arch_coal import ROOT as MATCH
from arch_coal_export import GROUPS, checksums, violations
from arch_data import OUT, membership
from arch_eval import KEYS, score
from arch_process_export import digest
from arch_stats import draws, resample
from arch_unified_cache import ROOT
from harness import emit, read
from q3data import O, Q, write
from q3metrics import metrics, targets

EXPORT = OUT / "export_for_process_4b_unified"
SIZES = (4996, 97862)
SIGN = np.array([1, -1, 1, 1])
P = np.array([[0.01, 0.05, 0.1, 0.5, 2.5], [0.09, 0.9, 0.9, 0.9, 0.9]])


def sites_check(sites, z):
    assert sites.shape == (3, 200, 2, 6) and np.isfinite(sites).all() and (sites > 0).all()
    a, b, h = sites.astype(float)[:, :, :, :, None]

    def loading(p):
        v = b * p
        w = a * b / (1 + v) ** 2
        return (a * v / (1 + v)).sum(2), (w * h).sum(2) / w.sum(2)

    curve = [v.reshape(len(z), -1)[:, :7] for v in loading(P[None, :, None, :])]
    np.testing.assert_allclose(np.hstack(curve), z, rtol=1e-5, atol=2e-6)
    q, heat = loading(np.r_[0, 1e-13, np.geomspace(1e-9, 100, 201)])
    assert (q[:, :, 0] == 0).all() and (np.diff(q, axis=2) >= -1e-12).all() and (heat > 0).all()
    k = (a * b).sum(2)[:, :, 0]
    np.testing.assert_allclose(q[:, :, 1] * 1e13, k, rtol=1e-5, atol=1e-10)
    assert (z > 0).all() and np.isfinite(z).all()
    return k


def candidate(size, meta, pop):
    name = f"unified_{size}"
    folder = ROOT / name
    info = json.loads((folder / "fit.json").read_bytes())
    spec = json.loads((folder / "split.json").read_bytes())
    split = spec["split"]
    assert (info["kind"], info["seed"], info["sizes"]) == (name, 1, [size, 200, 200])
    assert spec["columns"] == NAMES and spec["seed"] == 1 and spec["fold"] == 0
    expected = (
        json.loads((MATCH / "split.json").read_bytes())["split"]
        if size == 4996
        else {k: pop[k] for k in PARTS}
    )
    assert split == expected and split["test"] == pop["test"]
    assert info["device"]["smi"].startswith("1,") and info["peak_reserved"] <= info["device"]["cap"]
    assert (
        digest(folder / "best.pt") == info["sha256"] and digest(folder / "split.json") == info["split_sha256"]
    )
    assert spec["graph_sha256"] == digest(ROOT / "full.json") and spec["features_sha256"] == digest(
        OUT / "full_arrays.npz"
    )
    for n, h in spec["sources"].items():
        assert digest(Path("src") / n) == h
    assert (
        info["params"] <= 8000000 and info["physics"]["bad"] == 0 and info["physics"]["gas_profiles"] == 400
    )
    for key in ("group", "sha256"):
        groups = [{s for c in part for s in meta[c][key].split("|")} for part in split.values()]
        assert len(set.union(*groups)) == sum(map(len, groups))
    curve = json.loads((folder / "curve.json").read_bytes())
    assert len(curve) == info["epochs"] and all(r["n"] == size for r in curve)
    assert info["epoch"] == np.argmin([r["val"] for r in curve])
    with np.load(folder / "pred.npz") as d:
        assert list(d["ids"]) == pop["test"]
        z = d["pred"].astype(float)
        k = sites_check(d["sites"], z)
        va = d["validation"].astype(float)
    with np.load(OUT / "full_arrays.npz") as a:
        index = {c: i for i, c in enumerate(a["ids"])}
        y = a["y"][[index[c] for p in PARTS for c in split[p]]][:, COLUMNS].astype(float)
    val = (abs(va[:, :7] - y[size : size + 200, :7]) / y[:size, :7].std(0)).mean()
    np.testing.assert_allclose(
        val, [info["best_val"], info["val_replay"], curve[info["epoch"]]["val"]], rtol=3e-5, atol=1e-6
    )
    info["prediction_sha256"] = digest(folder / "pred.npz")
    return z, k, info, y[-200:]


def references(ids, y):
    assert (
        digest(ORIGINAL / "SHA256SUMS") == "90a76b8e98868007df1c63be49a5fdae78f3dff209c3b686409cac031a6a112b"
    )
    for line in (ORIGINAL / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ", 1)
        assert digest(ORIGINAL / n) == h
    rows = read(ORIGINAL / "aligned.csv")
    assert [(r["sample_id"], r["task"]) for r in rows] == [(c, n) for c in ids for n in NAMES]
    np.testing.assert_array_equal(np.array([float(r["truth"] or "nan") for r in rows]).reshape(200, 14), y)
    refs = {
        m: np.array([float(r[m]) for r in rows]).reshape(200, 14)
        for m in ("spb_multi", "phys_4996", "phys_97862")
    }
    for m in ("spb_multi", "phys_4996"):
        raw = read(ORIGINAL / m / "raw_pred.csv")
        np.testing.assert_array_equal(
            refs[m], np.array([float(r["prediction"]) for r in raw]).reshape(200, 14)
        )
    q = Q / "runs/independent/0/pore/pred.csv"
    geo = {}
    for r in read(q):
        if r["task"] not in NAMES[:7]:
            continue
        key = r["sample_id"], r["task"]
        assert key not in geo and r["seed"] == "1" and r["fold"] == "0" and r["kind"] == "pore"
        geo[key] = (float(r["truth"]), float(r["prediction"]))
    assert len(geo) == 1400
    gt, gz = np.array([[geo[c, n] for n in NAMES[:7]] for c in ids]).transpose(2, 0, 1)
    np.testing.assert_allclose(gt, y[:, :7], rtol=1e-7)
    refs["geo_97862"] = gz
    return refs


def table(models, y, family):
    macro = []
    per_target = []
    paired = []
    weight, _ = draws(family, np.zeros(len(y)), 2000)
    for panel, sl in GROUPS.items():
        t = y[:, sl]
        points = {}
        boots = {}
        for name, z in models.items():
            if z.shape[1] < sl.stop:
                continue
            v = z[:, sl]
            m = score(t, v)
            np.testing.assert_allclose(m, recompute(t, v), rtol=1e-10, atol=1e-10)
            points[name] = m
            boots[name] = resample(t, v, weight)
            assert np.isfinite(boots[name]).all()
            macro.append(
                dict(
                    panel=panel,
                    model=name,
                    n_ids=int(np.isfinite(t).any(1).sum()),
                    **dict(zip(KEYS, m, strict=True)),
                )
            )
            for j in range(sl.start, sl.stop):
                keep = np.isfinite(y[:, j])
                per_target.append(dict(model=name, target=NAMES[j], **metrics(y[keep, j], z[keep, j])))
        for size in SIZES:
            name = f"unified_{size}"
            if name not in points:
                continue
            for ref in ("spb_multi", f"phys_{size}", "geo_97862"):
                if ref not in points:
                    continue
                gain = (points[ref] - points[name]) * SIGN
                lo, hi = np.quantile((boots[ref] - boots[name]) * SIGN, [0.025, 0.975], axis=0)
                for j, k in enumerate(KEYS):
                    paired.append(
                        {
                            "panel": panel,
                            "metric": k,
                            "model": name,
                            "reference": ref,
                            "reference_score": points[ref][j],
                            "score": points[name][j],
                            "gain": gain[j],
                            "low": lo[j],
                            "high": hi[j],
                            "matched_supervision": int(
                                ref == f"phys_{size}" and size == 4996 or ref == "spb_multi" and size == 4996
                            ),
                        }
                    )
    return macro, per_target, paired


def family_sensitivity(models, y, family):
    """Delete one evaluation family at a time, without refitting or choosing models."""
    rows = []
    for panel, sl in GROUPS.items():
        for size in SIZES:
            model = f"unified_{size}"
            if model not in models:
                continue
            diff = np.abs(models["spb_multi"][:, sl] - y[:, sl]) - np.abs(models[model][:, sl] - y[:, sl])
            for name in np.unique(family):
                mask = family == name
                labeled = np.isfinite(diff[mask]).any(1)
                rows.append(
                    {
                        "panel": panel,
                        "model": model,
                        "reference": "spb_multi",
                        "family": name,
                        "ids": int(mask.sum()),
                        "labeled_ids": int(labeled.sum()),
                        "mae_gain_family": np.nanmean(diff[mask], axis=0).mean() if labeled.any() else None,
                        "mae_gain_others": np.nanmean(diff[~mask], axis=0).mean(),
                    }
                )
    return rows


def export(stage, name, ids, z):
    source = Path(__file__).resolve().parents[2] / "wt-process-audit" / "src"
    sys.path.insert(0, str(source))
    os.environ["A"] = str(O)
    from process_regret import COAL, load_predictions

    assert COAL == NAMES[:7]
    file = stage / name / "pred.csv"
    file.parent.mkdir(exist_ok=True)
    kind = "porecavnet_" + name
    rows = [
        {"sample_id": c, "task": k, "kind": kind, "seed": 1, "fold": 0, "prediction": z[i, j]}
        for i, c in enumerate(ids)
        for j, k in enumerate(NAMES)
    ]
    assert len(rows) == 2800
    emit(file, rows)
    saved = read(file)
    assert [(r["sample_id"], r["task"]) for r in saved] == [(c, n) for c in ids for n in NAMES]
    assert all(r["seed"] == "1" and r["fold"] == "0" and r["kind"] == kind for r in saved)
    np.testing.assert_array_equal(np.array([float(r["prediction"]) for r in saved]).reshape(200, 14), z)
    back, actual = load_predictions([file], COAL, dict.fromkeys(ids, 0), 1)
    assert actual == kind and "pore" in actual and set(back) == set(ids)
    np.testing.assert_array_equal([back[c] for c in ids], z[:, :7])
    return digest(source / "process_regret.py")


def main(matched=False):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    meta, pop, _ = membership()
    ids = pop["test"]
    family = np.array([meta[c]["group"] for c in ids])
    assert len(set(family)) == 12
    target = targets("independent", ids)
    y = np.stack([target[c] for c in ids])[:, COLUMNS].astype(float)
    models = references(ids, y)
    stage = ROOT / "matched_review" if matched else OUT / ".unified_export"
    stage.mkdir(exist_ok=True)
    reports = {}
    kh = []
    for size in (4996,) if matched else SIZES:
        name = f"unified_{size}"
        z, k, info, t = candidate(size, meta, pop)
        np.testing.assert_array_equal(t, y)
        models[name] = z
        reports[name] = info
        kh.extend([{"model": name, "sample_id": c, "CO2": k[i, 0], "N2": k[i, 1]} for i, c in enumerate(ids)])
        if not matched:
            info["reader_sha256"] = export(stage, name, ids, z)
    macro, per, paired = table(models, y, family)
    emit(stage / "metrics.csv", macro)
    emit(stage / "per_target.csv", per)
    emit(stage / "paired.csv", paired)
    if not matched:
        emit(stage / "family_sensitivity.csv", family_sensitivity(models, y, family))
    emit(stage / "henry_mol_kg_bar.csv", kh)
    results = []
    for name, z in models.items():
        r, _ = violations(name, ids, z)
        results.extend(r)
        if name in reports:
            assert all(a["any_bad_ids"] == 0 for a in r)
    emit(stage / "violations.csv", results)
    emit(
        stage / "aligned.csv",
        [
            dict(
                sample_id=c,
                family=family[i],
                task=n,
                truth=y[i, j] if np.isfinite(y[i, j]) else None,
                **{m: z[i, j] if z.shape[1] > j else None for m, z in models.items()},
            )
            for i, c in enumerate(ids)
            for j, n in enumerate(NAMES)
        ],
    )
    write(
        stage / "metadata.json",
        {
            "models": reports,
            "keys": "sample_id, task. All rows seed 1, fold 0. Positive raw q (mol/kg) and Qst (kJ/mol), pressure suffix bar, 298 K. No value repair or imputation. The fixed-bed reader uses loadings only.",
            "comparators": "Same held-out 200 development IDs in 12 families. Raw 4996 SpbNet and Phys use the same 14 targets as matched Unified. 97862 Unified uses the same 14 targets with more structures. Original 97862 Geo and Phys had additional target gases. SpbNet backbone was externally pretrained.",
            "scores": "Only finite labels contribute, 159 observations per N2 heat pressure. Equally weighted pressure scores. Positive gain favors Unified, family-paired marginal 95% CIs with 2000 draws, seed 4417. No blind inference.",
            "source_4b_manifest": digest(ORIGINAL / "SHA256SUMS"),
            "source_geo": digest(Q / "runs/independent/0/pore/pred.csv"),
        },
    )
    expected = checksums(stage)
    (stage / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in expected.items()))
    assert expected == checksums(stage)
    print([r for r in macro if r["model"] in reports])
    if not matched:
        if EXPORT.exists():
            assert checksums(EXPORT) == expected and digest(EXPORT / "SHA256SUMS") == digest(
                stage / "SHA256SUMS"
            )
            shutil.rmtree(stage)
        else:
            stage.rename(EXPORT)
        print("published", EXPORT, digest(EXPORT / "SHA256SUMS"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--matched", action="store_true")
    main(p.parse_args().matched)
