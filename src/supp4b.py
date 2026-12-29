"""Only the pre-registered 4B development split is admissible."""
import json
from pathlib import Path
import numpy as np
from arch_coal import ROOT as MATCH, PARTS, NAMES, COLUMNS
from arch_data import OUT, HASH
from arch_process_export import digest
from q3data import Q, permitted, write

DEST = Path("outputs/stage3_supp")
A, B, RUN = (DEST / s for s in ("s3", "s4", "runs"))
LOCK = MATCH / "split.json"
SIZES = [500, 1000, 2000, 4996]


def readjson(p):
    return json.loads(p.read_bytes())


def cohort():
    assert digest(LOCK) == "a9c3a7b6acf0019859b704dead224c449c63ab6b1918313104552928a4c6b311"
    spec = readjson(LOCK)
    assert spec["columns"] == NAMES
    assert digest(Q/"cohort.json") == HASH["cohort.json"] == spec["hashes"]["cohort"]
    pop = readjson(Q/"cohort.json")
    split = [spec["split"][p] for p in PARTS]
    assert split[1:] == [pop["val"], pop["test"]] and set(split[0]) <= set(pop["independent"])
    meta = permitted()
    ids = sum(split, [])
    assert len(set(ids)) == len(ids) == 5396 and all(meta[c]["role"] == "dev" for c in ids)
    for k in ["group","sha256"]:
        groups = [{v for c in s for v in meta[c][k].split("|")} for s in split]
        assert all(all(v for v in g) for g in groups)
        assert list(map(len,groups)) == spec["counts"][k]
        assert len(set.union(*groups)) == sum(map(len,groups))
    return meta, pop, split


def subset(n):
    assert n in SIZES
    meta, pop, split = cohort()
    g = [meta[c]["group"] for c in split[0]]
    families, counts = np.unique(g, return_counts=True)
    assert sorted(counts) == [1,1,4994]
    common = families[counts.argmax()]
    main = [c for c in split[0] if meta[c]["group"] == common]
    keep = set(np.random.default_rng(1).permutation(main)[:n-2])
    split[0] = [c for c in split[0] if c in keep or meta[c]["group"] != common]
    assert len(split[0]) == n
    return split, pop


def data(n):
    split, pop = subset(n)
    ids = sum(split, [])
    idx = {c:i for i,c in enumerate(pop["full"])}
    ii = [idx[c] for c in ids]
    assert digest(OUT/"full_arrays.npz") == readjson(LOCK)["hashes"]["arrays"]
    with np.load(OUT/"full_arrays.npz") as a:
        assert list(a["ids"]) == pop["full"]
        y = a["y"][ii][:, COLUMNS]
    assert np.isfinite(y[:,:7]).all() and np.isfinite(y[:n]).any(0).all()
    spec = dict(columns=NAMES, split=dict(zip(PARTS,split)), seed=1, source=digest(LOCK))
    return split, ii, y, spec


def manifest(path):
    file = path/"SHA256SUMS"
    file.write_text("".join(f"{digest(p)}  {p.name}\n" for p in sorted(path.iterdir()) if p.is_file() and p!=file))
    print(file,digest(file))
