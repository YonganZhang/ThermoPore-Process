"""Check packed nonblind grid identity against the immutable 4B row manifest."""
import hashlib
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from harness import read
from inventory import D
from supp4b import MATCH, DEST, LOCK, cohort, digest, readjson, write


def verify():
    _,_,split = cohort()
    path = Path(os.environ["R"])/"data/splits.json"
    assert digest(path)==readjson(LOCK)["hashes"]["packed_index"]
    raw = readjson(path)
    ordered = raw["train"]+raw["val"]+raw["test"]
    table = MATCH/"grid_sha256.csv"
    rows = read(table)
    assert len(rows)==5396 and {r["sample_id"] for r in rows}==set(sum(split,[]))
    grid = np.load(D/"grid.npy",mmap_mode="r")
    assert len(grid)==len(ordered)==len(set(ordered))

    def one(row):
        idx=int(row["packed_index"])
        assert ordered[idx]==row["sample_id"]
        data=grid[idx]
        assert np.isfinite(data).all()
        assert hashlib.sha256(data.tobytes()).hexdigest()==row["grid_sha256"]
        return idx

    with ThreadPoolExecutor(max_workers=6) as pool:
        indices=list(pool.map(one,rows))
    assert len(set(indices))==5396
    result=dict(nonblind_grid_matches=len(indices),manifest_sha256=digest(table),
                model_init_sha256=digest(D/"tensors.pt"),packed_index_sha256=digest(path))
    print(result)
    write(DEST/"input_check.json",result)


if __name__=="__main__":
    verify()
