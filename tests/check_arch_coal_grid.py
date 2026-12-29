"""Read only the 5396 allowed packed PES rows sequentially and fingerprint them."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from arch_coal import ROOT, inputs
from harness import emit
from inventory import D


def main():
    _, split, _, _, spec = inputs()
    assert json.loads((ROOT / "split.json").read_bytes()) == spec
    d = json.loads((Path(os.environ["R"]) / "data/splits.json").read_bytes())
    index = {c: i for i, c in enumerate(d["train"] + d["val"] + d["test"])}
    ids = sorted((c for part in split for c in part), key=index.__getitem__)
    grid = np.load(D / "grid.npy", mmap_mode="r")
    assert len(index) == len(grid)

    def audit(c):
        a = grid[index[c]]
        assert np.isfinite(a).all()
        return {
            "sample_id": c,
            "packed_index": index[c],
            "grid_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(audit, ids))
    assert len(checks) == 5396
    emit(ROOT / "grid_sha256.csv", checks)
    print(len(checks), "finite PES tensors,", len({r["grid_sha256"] for r in checks}), "distinct tensors")


if __name__ == "__main__":
    main()
