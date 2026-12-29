"""Complete pilot reference curves and replicate them at the candidate seeds.
No call to the legacy pilot dispatcher or its lock-reading guard.
"""

import argparse
import gc
import json
import pickle

import numpy as np

from arch_data import OUT, gpu, membership
from harness import read
from q3data import C3, O, sha, write
from q3metrics import metrics, partition, targets


def main(seed=7):
    from pilot import Packed, fit

    info = gpu()
    _meta, pop, folds = membership()
    raw = (O / "pilot.json").read_bytes()
    assert sha(raw) == "61a225b6201537b62fa0155f97535b441a35f98ba115393985b3066c958592f0"
    assert json.loads(raw)["B"] == folds[C3]
    cache = Packed(C3)
    t = targets(C3, pop[C3])
    sizes = {}
    for path in sorted((OUT / "packed").glob("core-*.pkl")):
        names, atoms, *_ = pickle.loads(path.read_bytes())
        sizes.update({i: (a,) for i, a in zip(names, atoms)})
    assert set(t) <= sizes.keys() and set(t) <= cache.index.keys()
    for kind in ["spb_multi", "spb_single"]:
        labels = t if kind == "spb_multi" else {c: r[:1] for c, r in t.items()}
        ids = []
        z = []
        base = OUT / f"spb{seed}" / kind
        for f in range(5):
            split = partition(folds[C3], f)
            test = split[2]
            ids += test
            if seed == 7 and f < 2:
                folder = O / "runs/B" / f"7-{f}" / kind

                def values(file, key, folder=folder, test=test):
                    rows = read(folder / file)
                    assert [r["sample_id"] for r in rows] == test and all(int(r["seed"]) == 7 for r in rows)
                    return [float(r[key]) for r in rows]

                assert np.allclose(values("truth.csv", "truth"), [np.exp(t[c][0]) for c in test], atol=2.0e-6)
                z.extend(values("pred.csv", "prediction"))
            else:
                folder = base / str(f)
                dest = folder / "pred.npz"
                if not dest.exists():
                    pred = fit("B", kind, seed, f, split, sizes, labels, folder, info, cache=cache)
                    with dest.with_suffix(".part").open("wb") as file:
                        np.savez(file, ids=test, pred=pred[:, 0])
                    dest.with_suffix(".part").replace(dest)
                    gc.collect()
                run = json.loads((folder / "training.json").read_bytes())
                assert (run["seed"], run["fold"], run["task"], run["kind"]) == (seed, f, "B", kind)
                assert len(run["curve"]) == 20 and run["params"] > 153_000_000
                data = np.load(dest)
                assert list(data["ids"]) == test
                z.extend(data["pred"])
            print(kind, f, metrics(np.exp([t[c][0] for c in test]), z[-len(test) :]))
        assert sorted(ids) == pop[C3]
        y = np.exp([t[c][0] for c in ids])
        np.savez(base / "oof.npz", ids=ids, pred=np.array(z)[:, None], y=y[:, None])
        write(base / "metrics.json", metrics(y, z))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed", type=int, choices=(1, 7, 19), default=7)
    main(cli.parse_args().seed)
