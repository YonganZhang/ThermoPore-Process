"""Audit raw 4B predictions and publish the two long-format process inputs."""

import json
import os
import sys
from pathlib import Path

import numpy as np

from arch_close import recompute
from arch_coal import COLUMNS, DEST, KINDS, NAMES, ROOT, inputs
from arch_data import OUT
from arch_eval import KEYS, score
from arch_process_export import DEST as PROCESS
from arch_process_export import digest
from arch_stats import draws, resample
from harness import emit, read
from q3data import O, write
from q3metrics import metrics, targets

PRESSURES = {"CO2": slice(0, 5), "N2": slice(5, 7)}
GROUPS = {"CO2_q": slice(0, 5), "N2_q": slice(5, 7), "CO2_heat": slice(7, 12), "N2_heat": slice(12, 14)}
FLOOR = 1e-8
REPS = 2000


def validate_source(name, ids, y):
    path = ROOT / name
    rep = json.loads((path / "fit.json").read_bytes())
    assert rep["kind"] == name and rep["seed"] == 1 and rep["split_sha256"] == digest(ROOT / "split.json")
    assert rep["sha256"] == digest(path / "best.pt")
    assert rep["peak_reserved"] <= rep["device"]["cap"] and rep["device"]["smi"].startswith("1,")
    history = json.loads((path / "curve.json").read_bytes())
    assert len(history) == rep["epochs"] and all(r["n"] == 4996 for r in history)
    criterion = "best_val" if name == "spb_multi" else "val"
    vals = [r[criterion] for r in history]
    assert rep["epoch"] == int(np.argmin(vals)) and min(vals) == rep["best_val"]
    with np.load(path / "pred.npz") as src:
        assert list(src["ids"]) == ids
        z, va = src["pred"].astype(float), src["validation"].astype(float)
    assert z.shape == va.shape == (200, 14) and np.isfinite(z).all() and np.isfinite(va).all()
    sd = y[:4996, :7].astype(float).std(0)
    replay = (abs(va[:, :7] - y[4996:5196, :7]) / sd).mean()
    np.testing.assert_allclose(replay, rep["val_replay"], rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(replay, rep["best_val"], rtol=0.005, atol=1e-5)
    return z, rep


def context(ids):
    p = PROCESS / "hmof_co2_n2_phys_seed1.csv"
    assert digest(p) == "9a7102b4a9e0901969688cad6299e5e1e3ffaec3741fad3270baf4c2d8ed628c"
    rows = read(p)
    assert [r["sample_id"] for r in rows] == ids
    return np.array([[float(r[k]) for k in NAMES] for r in rows])


def export(folder, name, ids, z):
    path = folder / name
    path.mkdir(exist_ok=True)
    # User-facing process reader rejects q <= 0. Neither Qst nor decreasing pairs are projected.
    adapter = z.copy()
    i, j = np.where(z[:, :7] <= 0)
    adapter[i, j] = FLOOR
    changed = [
        {"sample_id": ids[a], "task": NAMES[b], "raw": z[a, b], "replay": FLOOR}
        for a, b in zip(i, j, strict=True)
    ]
    for filename, v in (("raw_pred.csv", z), ("pred.csv", adapter)):
        table = [
            {"sample_id": c, "task": task, "kind": KINDS[name], "seed": 1, "fold": 0, "prediction": v[k, j]}
            for k, c in enumerate(ids)
            for j, task in enumerate(NAMES)
        ]
        file = path / filename
        emit(file, table)
        rows = read(file)
        keys = [(r["sample_id"], r["task"]) for r in rows]
        assert len(set(keys)) == len(rows) == 2800
        assert keys == [(c, n) for c in ids for n in NAMES]
        assert all((r["kind"], r["fold"], r["seed"]) == (KINDS[name], "0", "1") for r in rows)
        np.testing.assert_array_equal(np.array([float(r["prediction"]) for r in rows]).reshape(200, 14), v)
    write(path / "adapted_points.json", changed)
    return adapter, changed


def loader(folder, ids, adapted):
    src = Path(__file__).resolve().parents[2] / "wt-process-audit" / "src"
    sys.path.insert(0, str(src))
    os.environ["A"] = str(O)
    from process_regret import COAL, load_predictions

    assert COAL == NAMES[:7]
    for name, v in adapted.items():
        back, kind = load_predictions([folder / name / "pred.csv"], COAL, dict.fromkeys(ids, 0), 1)
        assert kind == KINDS[name] and ("spb" if name == "spb_multi" else "pore") in kind
        np.testing.assert_array_equal([back[c] for c in ids], v[:, :7])
    return digest(src / "process_regret.py")


def violations(name, ids, z):
    result = []
    details = []
    for tol in [0.0, 1e-6]:
        negatives = []
        decreases = []
        nonpositive = []
        for gas, sl in PRESSURES.items():
            v = z[:, sl]
            neg = v < -tol
            dec = np.diff(v, axis=1) < -tol
            negatives.append(neg)
            decreases.append(dec)
            nonpositive.append(v <= 0)
            if tol == 0:
                for i in np.flatnonzero((v <= 0).any(1) | dec.any(1)):
                    details.append(
                        {
                            "model": name,
                            "sample_id": ids[i],
                            "gas": gas,
                            "negative": bool(neg[i].any()),
                            "decrease": bool(dec[i].any()),
                            "loadings": v[i].tolist(),
                        }
                    )
        for gas, indices in [("CO2", [0]), ("N2", [1]), ("either", [0, 1])]:
            neg, dec, np0 = [
                np.hstack([flags[i] for i in indices]) for flags in (negatives, decreases, nonpositive)
            ]
            fail = neg.any(1) | dec.any(1)
            result.append(
                {
                    "model": name,
                    "gas": gas,
                    "tolerance": tol,
                    "ids": len(z),
                    "negative_points": int(neg.sum()),
                    "negative_ids": int(neg.any(1).sum()),
                    "nonpositive_points": int(np0.sum()),
                    "decreasing_intervals": int(dec.sum()),
                    "decreasing_ids": int(dec.any(1).sum()),
                    "any_bad_ids": int(fail.sum()),
                    "any_bad_pct": 100 * float(fail.mean()),
                }
            )
    return result, details


def scores(y, models, family):
    point = []
    per = []
    paired = []
    w, _ = draws(family, np.zeros(len(family)), REPS)
    for name, z in models.items():
        for j, k in enumerate(NAMES):
            mask = np.isfinite(y[:, j])
            per.append(dict(model=name, target=k, **metrics(y[mask, j], z[mask, j])))
    for panel, sl in GROUPS.items():
        t = y[:, sl]
        valid = np.isfinite(t)
        good = np.ones(len(w), bool)
        for col in t.T:
            v = col[np.isfinite(col)]
            wt = w[:, np.isfinite(col)].astype(float)
            good &= (wt.sum(1) * (wt @ (v * v)) - (wt @ v) ** 2) > 1e-8
        assert good.sum() > 0.98 * REPS
        values = {}
        boot = {}
        for name, z in models.items():
            values[name] = score(t, z[:, sl])
            np.testing.assert_allclose(values[name], recompute(t, z[:, sl]), rtol=1e-11, atol=1e-12)
            point.append(
                dict(
                    panel=panel,
                    model=name,
                    n_ids=int(valid.any(1).sum()),
                    observations=int(valid.sum()),
                    **dict(zip(KEYS, values[name], strict=True)),
                )
            )
            if name in KINDS:
                boot[name] = resample(t, z[:, sl], w[good])
        sign = np.array([1, -1, 1, 1])
        gain = (values["spb_multi"] - values["phys_4996"]) * sign
        lo, hi = np.quantile((boot["spb_multi"] - boot["phys_4996"]) * sign, [0.025, 0.975], axis=0)
        assert np.isfinite(lo + hi).all()
        for j, key in enumerate(KEYS):
            paired.append(
                {
                    "panel": panel,
                    "metric": key,
                    "spb_multi": values["spb_multi"][j],
                    "phys_4996": values["phys_4996"][j],
                    "gain": gain[j],
                    "ci_low": lo[j],
                    "ci_high": hi[j],
                    "draws": REPS,
                    "valid_draws": int(good.sum()),
                }
            )
    return point, per, paired


def checksums(directory):
    return {
        str(p.relative_to(directory)): digest(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "SHA256SUMS"
    }


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    meta, split, _, y, spec = inputs()
    assert json.loads((ROOT / "split.json").read_bytes()) == spec
    ids = split[2]
    family = np.array([meta[c]["group"] for c in ids])
    all_ids = [c for part in split for c in part]
    truth = targets("independent", all_ids)
    np.testing.assert_array_equal(y, np.stack([truth[c] for c in all_ids])[:, COLUMNS])
    folder = OUT / ".coal_export_stage"
    folder.mkdir(exist_ok=True)
    models = {}
    reports = {}
    adapted = {}
    changes = {}
    for name in KINDS:
        models[name], reports[name] = validate_source(name, ids, y)
        adapted[name], changes[name] = export(folder, name, ids, models[name])
    parser = loader(folder, ids, adapted)
    models["phys_97862"] = context(ids)
    y = y[-200:].astype(float)
    point, per, paired = scores(y, models, family)
    emit(folder / "metrics.csv", point)
    emit(folder / "per_target.csv", per)
    emit(folder / "paired.csv", paired)
    rows = []
    details = []
    for name, z in models.items():
        r, d = violations(name, ids, z)
        rows.extend(r)
        details.extend(d)
    emit(folder / "violations.csv", rows)
    write(folder / "curve_details.json", details)
    emit(
        folder / "aligned.csv",
        [
            dict(
                sample_id=c,
                family=family[i],
                task=k,
                truth=y[i, j] if np.isfinite(y[i, j]) else None,
                **{n: v[i, j] for n, v in models.items()},
            )
            for i, c in enumerate(ids)
            for j, k in enumerate(NAMES)
        ],
    )
    write(folder / "split.json", spec)
    write(folder / "training.json", reports)
    write(
        folder / "metadata.json",
        {
            "units": "298 K. q in mol/kg, heat in positive kJ/mol, pressure suffix in bar.",
            "evaluation": "200 fixed development holdout IDs, 12 families. For N2 Qst both pressures have 159 labels. All predicted values are retained.",
            "training": "Seed 1, same 4996 train / 200 validation / 200 evaluation with disjoint IDs, families and CIF hashes. SpbNet uses the official pretrained backbone. Matched Phys starts from scratch. Equal supervised sample counts and targets. External pretraining membership unknown. Original Phys 97862 is context only.",
            "inference": "Point scores and violations use unmodified raw_pred.csv. pred.csv is for the fixed-bed parser only. Nonpositive q replaced by 1e-8 mol/kg for both models. No smoothing or monotonic projection. Heat outputs untouched and ignored by the scenario parser.",
            "changed_q_points": {k: len(v) for k, v in changes.items()},
            "changed_ids": {k: len({r["sample_id"] for r in v}) for k, v in changes.items()},
            "nonpositive_heat_points": {k: int((v[:, 7:] <= 0).sum()) for k, v in models.items()},
            "metrics": "Mean over pressure scores per gas. Top 5 absolute SSE, RMSE above or equal to the 95th absolute error percentile. Positive gain favors matched Phys. Percentile CIs recomputed from 2000 paired family draws, seed 4417, excluding draws with undefined target variance. Conditional on fixed models and unadjusted.",
            "process_regret_sha256": parser,
            "source_sha256": {
                str(p): digest(p)
                for name in KINDS
                for p in [
                    ROOT / name / "fit.json",
                    ROOT / name / "curve.json",
                    ROOT / name / "pred.npz",
                    ROOT / "split.json",
                    PROCESS / "hmof_co2_n2_phys_seed1.csv",
                ]
            },
        },
    )
    expected = checksums(folder)
    (folder / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in expected.items()))
    assert checksums(folder) == expected
    if DEST.exists():
        assert checksums(DEST) == expected and digest(DEST / "SHA256SUMS") == digest(folder / "SHA256SUMS")
        for p in sorted(folder.rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        folder.rmdir()
    else:
        folder.rename(DEST)
    print("Verified against actual process_regret.load_predictions", DEST, digest(DEST / "SHA256SUMS"))
    print("changed q points", {k: len(v) for k, v in changes.items()})
    print([r for r in rows if r["gas"] == "either" and r["tolerance"] == 0])
    print(point)


if __name__ == "__main__":
    main()
