"""Read-only feature assembly with explicit task column contracts."""

import json
import pickle

import numpy as np

from arch_data import OUT, membership
from q3data import C3, Q, labels
from q3metrics import CH, COLS, targets

MIX = [f"{gas}_q_{p}" for gas in ("Xe", "Kr") for p in [1, 5, 10]]


def arrayfile(name, ids):
    data = np.load(OUT / (name + ".npz"))
    assert list(data["ids"]) == ids
    return data["x"].astype("f")


def build(key, pop):
    ids = []
    stats = []
    nodes = []
    edges = []
    for s in json.loads((Q / "index.json").read_bytes())["shards"]:
        if not s["file"].startswith(key + "-"):
            continue
        names, _, _, d, n, e, _ = pickle.loads((OUT / "packed" / s["file"]).read_bytes())
        ids += names
        stats.append(d)
        nodes.append(n)
        edges.append(e)
    assert ids == pop[key]
    d = np.concatenate(stats)
    x = np.c_[d, arrayfile("lj_" + key, ids)]
    if key == "full":
        x = np.c_[x, arrayfile("hmof_geometry", ids)]
        data = labels()
        y = np.array([[data[i].get(k, np.nan) for k in COLS + MIX] for i in ids], dtype="f")
    else:
        x = np.c_[x, np.zeros((len(x), 5), "f")]
        y = np.full((len(x), 9), np.nan, "f")
        for task, sl in [(C3, slice(0, 3)), (CH, slice(3, None))]:
            t = targets(task, pop[task])
            for i, c in enumerate(ids):
                if c in t:
                    y[i, sl] = t[c]
    assert np.isfinite(x).all()
    dest = OUT / (key + "_arrays.npz")
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, ids=ids, x=x, n=np.concatenate(nodes), e=np.concatenate(edges), y=y)
    tmp.replace(dest)
    print(key, x.shape, y.shape)


def get(task, pop):
    key = "core" if task in (C3, CH) else "full"
    src = np.load(OUT / (key + "_arrays.npz"))
    ids = list(src["ids"])
    assert ids == pop[key]
    names = pop[task] if key == "core" else ids
    index = {c: i for i, c in enumerate(ids)}
    ii = [index[c] for c in names]
    x, n, e, y = [src[k][ii] for k in ("x", "n", "e", "y")]
    if task == C3:
        # log partition functions in the first two guest channels at 298K.
        lj = arrayfile("lj_c3", names)
        # Pa^-1 mol/kg. 1 A^3/u = 6.02214e-4 m^3/kg.
        prior = lj[:, 30:32] + np.log(6.02214076e-4 / (8.314462618 * 298 * x[:, 6:7]))
        x = np.c_[x, lj]
        y = y[:, :3]
    else:
        prior = np.zeros((len(names), 2), "f")
        if task == CH:
            y = y[:, 3:]
        elif task == "mix":
            y = y[:, 28:]
        else:
            y = y[:, :28]
    return names, (x, n, e, prior, y)


if __name__ == "__main__":
    import sys

    _, p, _ = membership()
    for k in sys.argv[1:]:
        build(k, p)
