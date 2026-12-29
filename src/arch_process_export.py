"""Verified keyed development predictions. CPU only, no training or model imports."""

import hashlib
import os

import numpy as np

from arch_data import OUT, membership
from arch_eval import SEEDS, ensemble
from harness import emit, read
from q3data import C3, write
from q3metrics import CH, COLS, columns, targets

DEST = OUT / "export_for_process"
PHYS = ("phys_seed1", "phys_ensemble")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest(directory):
    path = directory / "SHA256SUMS"
    files = sorted(p for p in directory.iterdir() if p.is_file() and p != path)
    path.write_text("".join(f"{digest(p)}  {p.name}\n" for p in files))
    print(path, digest(path), flush=True)


def verified(task, pop, folds):
    hashes = {
        path: h
        for h, path in (
            line.split("  ", 1) for line in (OUT / "close_21/evidence.sha256").read_text().splitlines()
        )
    }
    ids = pop["test"] if task == "independent" else pop[task]
    order = ids if task == "independent" else [c for part in folds[task] for c in part]
    assert len(set(order)) == len(order) == len(ids) and set(order) == set(ids)
    index = {c: j for j, c in enumerate(order)}
    ii = [index[c] for c in ids]
    expected = None
    if task != "independent":
        t = targets(task, ids)
        expected = np.stack([t[c] for c in ids]).astype(float)
        if task == C3:
            expected = np.exp(expected)
    zs = []
    sources = {}
    for seed in SEEDS:
        p = OUT / "transfer/full" / str(seed) / task / "oof.npz"
        h = digest(p)
        assert h == hashes[str(p)]
        sources[str(p.relative_to(OUT))] = h
        with np.load(p) as saved:
            assert list(saved["ids"]) == order
            z = saved["pred"][ii].astype(float)
            y = saved["y"][ii].astype(float)
        if expected is None:
            expected = y
        np.testing.assert_allclose(y, expected, rtol=1.0e-6, atol=1.0e-8, equal_nan=True)
        assert z.shape == y.shape and np.isfinite(z).all()
        zs.append(z)
    return ids, expected, {PHYS[0]: zs[0], PHYS[1]: ensemble(task, zs, "full")}, sources


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    meta, pop, folds = membership()
    folder = OUT / ".process_export_stage"
    folder.mkdir(exist_ok=True)
    files = {}
    sources = {}
    for task, prefix in [(CH, "core_ch4n2"), ("independent", "hmof_co2_n2")]:
        ids, _y, models, origin = verified(task, pop, folds)
        sources.update(origin)
        if task == CH:
            names = columns(CH)
            keep = list(range(6))
            fold = {c: i for i, part in enumerate(folds[CH]) for c in part}
            groups = [[0, 1, 2], [3, 4, 5]]
        else:
            keep = [j for j, k in enumerate(COLS) if k.startswith(("CO2_", "N2_"))]
            names = [COLS[j] for j in keep]
            groups = [list(range(5)), [5, 6]]
            assert len(names) == 14
        assert len(ids) == (3039 if task == CH else 200)
        for model, values in models.items():
            v = values[:, keep]
            assert (v >= 0).all() and all((np.diff(v[:, j], axis=1) >= -1e-6).all() for j in groups)
            rows = []
            for i, c in enumerate(ids):
                row = {"sample_id": c, "family": meta[c]["group"]}
                if task == CH:
                    row["fold"] = fold[c]
                row.update(zip(names, v[i], strict=True))
                rows.append(row)
            path = folder / f"{prefix}_{model}.csv"
            emit(path, rows)
            back = read(path)
            assert [r["sample_id"] for r in back] == ids
            np.testing.assert_array_equal(v, np.array([[float(r[k]) for k in names] for r in back]))
            files[path.name] = {
                "rows": len(ids),
                "unique_families": len({r["family"] for r in rows}),
                "sha256": digest(path),
            }
            print(path.name, files[path.name])
    write(
        folder / "metadata.json",
        {
            "recipe": "transfer/full",
            "key": "sample_id within file",
            "files": files,
            "source_sha256": sources,
            "members": {"phys_seed1": [1], "phys_ensemble": list(SEEDS)},
            "aggregation": "Arithmetic mean of raw member predictions per output. No clipping or imputation. Mean member Qst is an output average, not an implicit derivative of the averaged isotherm.",
            "units": {"pressure_suffix": "bar", "loading_or_q": "mol/kg", "heat": "positive Qst in kJ/mol"},
            "core_ch4n2": "Five-fold group OOF on the tabulated pressure coordinate. Effective CH4 and N2 curves, not established as pure-component isotherms. No Qst output. All 3039 predicted curves retained, including 15 IDs missing one or more labels.",
            "hmof_co2_n2": "One fixed held-out development split with 200 IDs, 12 families excluded from training. Pure CO2 and N2 at 298 K. Columns named *_heat_* are Qst at the corresponding pressure. These are predicted values, including for rows with missing heat labels.",
            "split": "Development only. CoRE models receive the frozen hMOF encoder. Independent hMOF models start from random weights and are trained on 97862 IDs.",
        },
    )
    manifest(folder)
    if DEST.exists():
        assert (folder / "SHA256SUMS").read_bytes() == (DEST / "SHA256SUMS").read_bytes()
        for p in folder.iterdir():
            assert digest(p) == digest(DEST / p.name)
            p.unlink()
        folder.rmdir()
    else:
        folder.rename(DEST)
    print(DEST, digest(DEST / "SHA256SUMS"))


if __name__ == "__main__":
    main()
