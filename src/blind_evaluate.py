"""CPU readback from the sealed predictions and the single extracted outcome snapshot."""

import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np

from blind_freeze import H, X, create, digest, jsonfile
from blind_stats import flags, score_panel
from harness import emit, read
from q3metrics import CH, COLS, columns

K3 = ["S_inf", "C3H8_Henry_298K", "C3H6_Henry_298K"]
MIX = [g + "_q_" + p for g in ("Xe", "Kr") for p in ("1", "5", "10")]
KEYS = COLS + MIX
PRED = H / "predictions"


def check(p):
    for line in p.read_text().splitlines():
        h, s = line.split("  ", 1)
        assert digest(Path(s)) == h, s


def projected_labels(raw, c):
    result = {}
    assert raw["name"] == c
    for section, suffix in [("isotherms", "q"), ("heats", "heat")]:
        for gas in raw[section]:
            if suffix == "heat" and len(gas["adsorbates"]) != 1:
                continue
            for r in gas["isotherm_data"]:
                for sp in r["species_data"]:
                    g = {
                        "CarbonDioxide": "CO2",
                        "Methane": "CH4",
                        "Nitrogen": "N2",
                        "Hydrogen": "H2",
                        "Xenon": "Xe",
                        "Krypton": "Kr",
                    }[sp["name"]]
                    assert gas["pressureUnits"] == "bar" and gas["temperature"] == {
                        "H2": 77,
                        "Kr": 273,
                        "Xe": 273,
                    }.get(g, 298)
                    assert gas["adsorptionUnits"].lower() == (
                        "kj/mol" if suffix == "heat" else "g/l" if g == "H2" else "mol/kg"
                    )
                    if g in ["Xe", "Kr"]:
                        assert sp["composition"] == (0.2 if g == "Xe" else 0.8)
                    key = f"{g}_{suffix}_{float(r['pressure']):g}"
                    assert key not in result
                    v = sp.get("adsorption")
                    result[key] = float(v) if v is not None else np.nan
    return result


def value(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return np.nan


def availability(meta, table, k, pairs, score):
    present = [(c, v) for c, v in pairs if math.isfinite(value(v))]
    return {
        "dataset": table,
        "target": k,
        "rows": len(pairs),
        "ids": len({c for c, _ in pairs}),
        "finite_rows": len(present),
        "finite_ids": len({c for c, _ in present}),
        "families": len({meta[c]["group"] for c, _ in present}),
        "scored": int(score and bool(present)),
    }


def outcomes(meta):
    schema = jsonfile(X / "schema.json")
    bench = jsonfile(H / "benchmark_blind.json")
    audit = []
    rows = []
    for table, records in bench.items():
        for j, key in enumerate(schema[table][1:], 1):
            audit.append(
                availability(meta, table, key, [(r[0], r[j]) for _, r in records], table == CH and j <= 6)
            )
    with zipfile.ZipFile(H / "hmof_blind.zip") as z:
        hm = {n[:-5]: projected_labels(json.loads(z.read(n)), n[:-5]) for n in z.namelist()}
    assert len(hm) == 12
    for k in sorted(set(KEYS).union(*(d.keys() for d in hm.values()))):
        audit.append(availability(meta, "mofdb", k, [(c, d[k]) for c, d in hm.items() if k in d], k in KEYS))
    for c, d in hm.items():
        for k in KEYS:
            v = d.get(k, np.nan)
            rows.append(
                {
                    "dataset": "hmof",
                    "sample_id": c,
                    "family": meta[c]["group"],
                    "task": k,
                    "truth": v if math.isfinite(v) else None,
                }
            )
    core = {}
    for _, r in bench[CH]:
        c = r[0]
        assert c not in core
        core[c] = {k: value(v) for k, v in zip(columns(CH), r[1:7], strict=True)}
        for k, v in core[c].items():
            rows.append(
                {
                    "dataset": "core",
                    "sample_id": c,
                    "family": meta[c]["group"],
                    "task": k,
                    "truth": v if math.isfinite(v) else None,
                }
            )
    assert len(core) == 17
    emit(H / "label_availability.csv", audit)
    emit(H / "truth.csv", rows)
    return {"hmof": hm, "core": core}


def predictions(dataset, ids):
    models = {}
    for p in sorted((PRED / dataset).glob("*/pred.csv")):
        m = p.parent.name
        rr = read(p)
        zz = {(r["sample_id"], r["task"]): float(r["prediction"]) for r in rr}
        keys = list(dict.fromkeys(r["task"] for r in rr))
        assert len(zz) == len(rr) == len(ids) * len(keys)
        assert all(r["fold"] == "0" and r["seed"] == ("-1" if "ensemble" in m else "1") for r in rr)
        assert all(math.isfinite(x) for x in zz.values())
        models[m] = {k: np.array([zz[c, k] for c in ids]) for k in keys}
    return models


def summarise(dataset, meta, truth, tables):
    ids = sorted(c for c in meta if c.startswith("hMOF-") == (dataset == "hmof"))
    family = np.array([meta[c]["group"] for c in ids])
    known = np.array([c in truth for c in ids])
    models = predictions(dataset, ids)
    panels = {}
    if dataset == "hmof":
        for k in KEYS:
            panels.setdefault(k.rsplit("_", 1)[0], []).append(k)
    else:
        panels = {"CH4_loading": columns(CH)[:3], "N2_loading": columns(CH)[3:]}
    for name, keys in panels.items():
        y = np.asarray([[truth.get(c, {}).get(k, np.nan) for k in keys] for c in ids], float)
        z = {m: np.stack([p[k] for k in keys], axis=1) for m, p in models.items() if set(keys) <= set(p)}
        assert z
        score_panel(
            dataset,
            name,
            keys,
            y,
            z,
            family,
            np.zeros(len(ids), int),
            tables,
            {m for m in z if m.startswith(("unified", "phys"))},
        )
        for i, j in zip(*np.where(np.isfinite(y)), strict=True):
            for m, p in z.items():
                tables["aligned"].append(
                    {
                        "dataset": dataset,
                        "panel": name,
                        "sample_id": ids[i],
                        "family": family[i],
                        "task": keys[j],
                        "model": m,
                        "truth": y[i, j],
                        "prediction": p[i, j],
                    }
                )
        for m, p in z.items():
            if name.endswith("_heat"):
                tables["heat_sign"].append(
                    {
                        "model": m,
                        "panel": name,
                        "ids": len(p),
                        "nonpositive_points": int((p <= 0).sum()),
                        "nonpositive_ids": int((p <= 0).any(1).sum()),
                    }
                )
                continue
            for scope, mask in [("all", np.ones(len(ids), bool)), ("labeled_ids", np.isfinite(y).any(1))]:
                if mask.any():
                    tables["violations"].append(
                        dict(dataset=dataset, panel=name, model=m, scope=scope, **flags(p[mask]))
                    )
    pair = COLS[:7] if dataset == "hmof" else columns(CH)
    n = 5 if dataset == "hmof" else 3
    for m, z in models.items():
        if "S_inf" in z:
            tested = set(K3) <= set(z)
            if tested:
                a, b, c = (z[k] for k in K3)
                bad = (a <= 0) | (b <= 0) | (c <= 0) | ~np.isclose(a, b / c, rtol=1e-5, atol=0)
            tables["henry"].append(
                {
                    "model": m,
                    "profiles": len(ids),
                    "testable": int(tested),
                    "nonpositive_S": int((z["S_inf"] <= 0).sum()),
                    "identity_bad": int(bad.sum()) if tested else None,
                    "bad_pct": 100 * float(bad.mean()) if tested else None,
                }
            )
        if not set(pair) <= set(z):
            continue
        a = np.stack([z[k] for k in pair], axis=1)
        dec = np.logical_or.reduce([(np.diff(q, axis=1) < 0).any(1) for q in (a[:, :n], a[:, n:])])
        nonpositive = (a <= 0).any(1)
        neg = (a < 0).any(1)
        for scope, mask in [("all", np.ones(len(ids), bool)), ("labeled_ids", known)]:
            bad = (nonpositive | dec)[mask]
            tables["violations"].append(
                {
                    "dataset": dataset,
                    "panel": "joint",
                    "model": m,
                    "scope": scope,
                    "n": int(mask.sum()),
                    "negative": int(neg[mask].sum()),
                    "nonpositive": int(nonpositive[mask].sum()),
                    "decreasing": int(dec[mask].sum()),
                    "negative_or_decreasing": int((neg | dec)[mask].sum()),
                    "bad": int(bad.sum()),
                    "bad_pct": float(100 * bad.mean()),
                }
            )
        for i, c in enumerate(ids):
            tables["process_support"].append(
                {
                    "dataset": dataset,
                    "sample_id": c,
                    "family": family[i],
                    "model": m,
                    "table_present": int(known[i]),
                    "complete_reference": int(
                        all(math.isfinite(truth.get(c, {}).get(k, np.nan)) for k in pair)
                    ),
                    "all_positive": int(not nonpositive[i]),
                    "decreasing": int(dec[i]),
                }
            )
    return len(models)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    check(H / "predictions.sha256")
    check(H / "opened.sha256")
    check(H / "preopen_source.sha256")
    meta = {r["id"]: r for r in read(H / "ids.csv")}
    actual = outcomes(meta)
    tables = {
        k: [] for k in ["metrics", "paired", "violations", "heat_sign", "henry", "aligned", "process_support"]
    }
    counts = {k: summarise(k, meta, v, tables) for k, v in actual.items()}
    assert sum(counts.values()) == 19
    for k, v in tables.items():
        emit(H / (k + ".csv"), v)
    print("metrics", len(tables["metrics"]), "paired", len(tables["paired"]))
    print(
        [
            r
            for r in tables["metrics"]
            if r["target"] == "macro"
            and r["metric"] == "mae"
            and r["model"] in ["unified", "unified_4996", "unified_97862", "spb_multi", "lightgbm"]
        ]
    )
    create(
        H / "summary.json",
        {
            "counts": counts,
            "metric_rows": len(tables["metrics"]),
            "pair_rows": len(tables["paired"]),
            "scope": "Single blind opening. Original 277 retained. Targets matched to physical conditions only. CH4/N2 are effective tabulated curves. MOFdb units are mol/kg for CO2, CH4, N2, Xe, Kr, g/L for H2 and kJ/mol for heat. Xe/Kr is 20/80 at 273 K. Other benchmark labels are inventoried without substituting incompatible frozen heads.",
            "warning": "Supplementary Phys C3 branch aborted on 2 flags in one batch of 530 gas profiles and was never retried. C3 has no blind truth. Direct regressors have no analytical low-pressure test. Inspect head_tests.json and henry.csv separately.",
            "process": "Six-column raw CSV files by domain and model under predictions. No imputation or clipping. Fold 0 means external split. Seed -1 denotes a supplementary ensemble. process_support.csv marks positivity and availability, without excluding any raw values from the accuracy analysis.",
            "statistics": "Positive gains favor candidate. Marginal 95% percentile family intervals. No hypothesis test on a single split. R2 unavailable on resamples with zero truth variance. Top5 uses all available rows for n below 5. See protocol.json.",
        },
    )


if __name__ == "__main__":
    main()
