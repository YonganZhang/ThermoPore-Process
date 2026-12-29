"""Locked development subset for the matched 4B training runs and CPU audit."""

import json
import os
from pathlib import Path

import numpy as np

from arch_data import OUT, membership
from arch_process_export import digest
from q3data import SPLIT, Q
from q3metrics import COLS

ROOT = OUT / "coal_4996"
DEST = OUT / "export_for_process_4b"
COLUMNS = [j for j, name in enumerate(COLS) if name.startswith(("CO2_", "N2_"))]
NAMES = [COLS[j] for j in COLUMNS]
KINDS = {"spb_multi": "spb_multi", "phys_4996": "porecavnet_phys_4996"}
PARTS = ("independent", "val", "test")


def inputs():
    meta, pop, _ = membership()
    packed = Path(os.environ["R"]) / "data/splits.json"
    assert digest(packed) == "7b2ffc2be0859d6ee6767c6917fa5d8c1842e4e193db876ac552e4e3701cf0b5"
    data = json.loads(packed.read_bytes())
    ordered = data["train"] + data["val"] + data["test"]
    allowed = set(ordered)
    assert len(allowed) == len(ordered) == 7000
    split = [[c for c in pop[p] if c in allowed] for p in PARTS]
    assert split[1:] == [pop["val"], pop["test"]]
    assert list(map(len, split)) == [4996, 200, 200]
    ids = [c for part in split for c in part]
    assert len(set(ids)) == len(ids) and all(meta[c]["role"] == "dev" for c in ids)
    counts = {}
    for key in ("group", "sha256"):
        values = [{v for c in s for v in meta[c][key].split("|")} for s in split]
        assert all(v for a in values for v in a)
        assert sum(map(len, values)) == len(set.union(*values))
        counts[key] = list(map(len, values))
    assert counts == {"group": [3, 1, 12], "sha256": [4996, 200, 200]}
    with np.load(OUT / "full_arrays.npz") as arr:
        assert list(arr["ids"]) == pop["full"]
        idx = {c: i for i, c in enumerate(pop["full"])}
        ii = [idx[c] for c in ids]
        y = arr["y"][ii][:, COLUMNS]
    assert y.shape == (5396, 14) and np.isfinite(y[:, :7]).all() and not np.isinf(y).any()
    assert np.isfinite(y[-200:]).sum(0).tolist() == [200] * 12 + [159, 159]
    spec = {
        "split": dict(zip(PARTS, split, strict=True)),
        "counts": counts,
        "seed": 1,
        "fold": 0,
        "columns": NAMES,
        "observed": [np.isfinite(v).sum(0).tolist() for v in np.split(y, [4996, 5196])],
        "hashes": {
            "cohort": digest(Q / "cohort.json"),
            "development_roles": SPLIT,
            "packed_index": digest(packed),
            "arrays": digest(OUT / "full_arrays.npz"),
        },
        "selection": "Mean train-standardized absolute error of seven loadings on 200 validation structures.",
        "support": "All eligible packed IDs of the existing independent development split in cohort order. No new split or hash reassignment. No validation or evaluation labels for fitting.",
    }
    return meta, split, ii, y, spec


if __name__ == "__main__":
    _, s, _, _, spec = inputs()
    print([len(v) for v in s], spec["counts"], spec["observed"], spec["hashes"])
