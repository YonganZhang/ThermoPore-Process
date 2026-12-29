"""Audit raw mixture rows separately from deduplicated fitting data."""

import io
import json
import zipfile

import numpy as np
import orjson

from arch_data import OUT, membership
from arch_pressure import mixture_pressure
from harness import read
from q3data import C3, D, O, labels, write


def henry():
    ids = set(json.loads((D / "extra_benchmarks" / C3 / "packed/splits.json").read_bytes())["train"])
    rows = [r for r in read(O / (C3 + ".csv")) if r["id"] in ids]
    assert len(rows) == len(ids)
    a = np.array([[float(r[str(j)]) for j in (4, 5, 6)] for r in rows])
    ok = (a > 0).all(1) & np.isfinite(a).all(1)
    k8, k6, s = a[ok].T
    err = abs(k8 / k6 / s - 1)
    return {
        "train": len(rows),
        "paired": len(err),
        "max_relative": float(max(err)),
        "median_relative": float(np.median(err)),
        "above_0055": int((err >= 0.0055).sum()),
    }


def decode(entry):
    pairs = [s for s in entry["isotherms"] if len(s["adsorbates"]) == 2]
    assert len(pairs) == 1
    x = pairs[0]
    assert (
        x["temperature"] == 273 and x["pressureUnits"] == "bar" and x["adsorptionUnits"].lower() == "mol/kg"
    )
    q = np.full((2, 3), np.nan)
    dev = []
    for row in x["isotherm_data"]:
        j = (1, 5, 10).index(row["pressure"])
        for sp in row["species_data"]:
            g = ("Xenon", "Krypton").index(sp["name"])
            assert sp["composition"] == (0.2, 0.8)[g]
            q[g, j] = sp["adsorption"]
        if np.isfinite(q[:, j]).all() and row.get("total_adsorption") is not None:
            dev.append(abs(q[:, j].sum() - row["total_adsorption"]))
    return q, max(dev, default=0.0)


def main():
    meta, pop, _folds = membership()
    rows = labels()
    ids = sorted(c for c in meta if c.startswith("hMOF-"))
    assert set(rows) == set(pop["full"]) <= set(ids)
    z = zipfile.ZipFile(io.BytesIO((D / "mofdb.zip").read_bytes()))
    names = [g + "_q_" + p for g in ["Xe", "Kr"] for p in ["1", "5", "10"]]
    vals = []
    dev = []
    geom = []
    clean = []
    for i, c in enumerate(ids):
        item = orjson.loads(z.read(c + ".json"))
        assert item["name"] == c
        q, err = decode(item)
        if c in rows:
            assert np.allclose(
                [rows[c].get(k, np.nan) for k in names], q.ravel(), equal_nan=True, rtol=0, atol=0
            )
            geom.append(
                [item[k] for k in ["pld", "lcd", "void_fraction", "surface_area_m2g", "surface_area_m2cm3"]]
            )
            clean.append(c)
        vals.append(q)
        dev.append(err)
        if i % 20000 == 0:
            print("checked", i, c)
    assert clean == pop["full"]
    geo = OUT / "hmof_geometry.npz"
    if geo.exists():
        with np.load(geo) as stored:
            assert np.array_equal(stored["ids"], clean) and np.allclose(stored["x"], geom)
    else:
        np.savez(geo, ids=np.array(clean), x=np.array(geom, dtype=float))
    allq = np.stack(vals)
    report = {
        "henry": henry(),
        "feed": [0.2, 0.8],
        "temperature": 273,
        "pressure_bar": [1, 5, 10],
        "species": ["Xe", "Kr"],
    }
    for name, sel in [("raw_nonblind", np.ones(len(ids), bool)), ("clean_nonblind", np.isin(ids, clean))]:
        a = allq[sel]
        complete = np.isfinite(a).all((1, 2))
        pos = (a > 0).all((1, 2)) & complete
        report[name] = {
            "n": len(a),
            "complete": int(complete.sum()),
            "positive": int(pos.sum()),
            "nonnegative_complete": int(((a >= 0).all((1, 2)) & complete).sum()),
            "missing": (~np.isfinite(a)).sum(0).tolist(),
            "negative": (a < 0).sum(0).tolist(),
            "zero": (a == 0).sum(0).tolist(),
            "max_total_residual": float(np.array(dev)[sel].max()),
            "median_selectivity": np.median(4 * a[pos, 0] / a[pos, 1], 0).tolist(),
            "species_nonmonotone": (np.diff(a[complete], axis=2) < -1.0e-6).any(2).sum(0).tolist(),
        }
        report[name]["interp_5bar"] = mixture_pressure(a)
    print(report)
    write(OUT / "mixture_pressure.json", report)


if __name__ == "__main__":
    main()
