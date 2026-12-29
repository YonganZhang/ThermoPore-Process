"""Compress existing graph shards and collect only permitted coordinate arrays."""

import io
import json
import multiprocessing as mp
import os
import pickle
import time
import zipfile
from pathlib import Path

import numpy as np
from ase.data import atomic_masses, atomic_numbers

from arch_data import OUT, membership
from families import atoms
from q3data import D, O, Q, sha

FF = Path(os.environ["R"]) / "src/spbnet/data/libs/GRIDAYS/FF/UFF_FF.def"


def lookup():
    # Frozen UFF parameters, epsilon/kB (K) and sigma (A).
    ff = np.zeros((119, 2))
    for line in FF.read_text().splitlines()[1:]:
        s = line.split()
        if len(s) >= 6 and s[1] in atomic_numbers:
            ff[atomic_numbers[s[1]]] = s[4:6]
    return ff


UFF = lookup()


def compact(x):
    z, e, v, ac, u, c, w, r, desc = x
    assert (UFF[z] > 0).all(), np.unique(z[UFF[z, 0] == 0])
    # Atom vectors transform covariantly. Dot products with the atom-to-cavity
    # unit vector are E(3) invariants, including under reflection.
    i, j = e.T
    d = np.linalg.norm(v, axis=1).clip(min=1.0e-6)
    l = np.exp(-(((d - 1.6) / 0.85) ** 2))
    vec = np.zeros((len(z), 3, 2), np.float32)
    np.add.at(vec, i, (v / d[:, None])[:, :, None] * np.stack([l, l * UFF[z[j], 0] / 60], 1)[:, None, :])
    i, j = ac.T
    d = np.linalg.norm(u, axis=1).clip(min=1.0e-6)
    unit = u / d[:, None]
    proj = (vec[i] * unit[:, :, None]).sum(1)
    ff = UFF[z[i]]
    attr = np.c_[d / 5, d - c[j, 0], ff[:, 0] / 80, ff[:, 1] / 3, z[i] / 25, np.exp(-d / 3), proj]
    assert np.array_equal(j, np.repeat(np.arange(len(c)), 12))
    # Largest volume landmarks. Preserve a closed-cell sentinel.
    n = 12
    order = np.argsort(-c[:, 1], kind="stable")[:n]
    k = len(order)
    nodes = np.zeros((n, 5 + attr.shape[1] * 2 + 2), np.float32)
    a = attr.reshape(len(c), 12, -1)
    src, dst = w.T
    nb = np.zeros((len(c), 2))
    np.maximum.at(nb[:, 0], src, r[:, 0])
    np.add.at(nb[:, 1], src, r[:, 0] / 12)
    nodes[:k] = np.c_[c, a.mean(1), a.std(1), nb][order]
    mat = np.zeros((len(c), len(c)))
    np.add.at(mat, (src, dst), np.exp(-r[:, 1] / 6) * (0.05 + r[:, 0]) ** 2)
    edges = np.zeros((n, n), np.float32)
    edges[:k, :k] = mat[order][:, order]
    edges = edges / (edges.sum(1, keepdims=True) + 1.0e-8)
    mass = atomic_masses[z].sum()
    stats = np.r_[
        desc,
        1 / desc[6],
        desc[4] / desc[6],
        UFF[z].mean(0),
        UFF[z].std(0),
        np.isin(z[:, None], [1]).mean(),
        (z == 6).mean(),
        (z == 7).mean(),
        (z == 8).mean(),
        (z > 20).mean(),
    ]
    return stats.astype("f"), nodes, edges, mass


def init():
    global zfile
    zfile = zipfile.ZipFile(io.BytesIO(blob))


def build(s):
    path = OUT / "packed" / s["file"]
    if path.exists():
        return
    buf = (Q / "graphs" / s["file"]).read_bytes()
    assert sha(buf) == s["sha256"]
    data = pickle.loads(buf)
    ids = list(data)
    assert set(ids) <= allowed
    xyz = []
    cells = []
    g = []
    for cid, x in data.items():
        raw = zfile.read(cid + ".cif")
        assert sha(raw) in meta[cid]["sha256"].split("|")
        a = atoms(raw)
        assert np.array_equal(a.numbers, x[0]), cid
        g.append(compact(x))
        xyz.append(np.c_[a.get_scaled_positions(), UFF[a.numbers]].astype("f"))
        cells.append(a.cell.array.astype("f"))
    out = (ids, xyz, np.stack(cells), *[np.stack(r) for r in zip(*g)])
    tmp = path.with_suffix(".part")
    tmp.write_bytes(pickle.dumps(out, protocol=5))
    tmp.replace(path)


def main():
    global meta, allowed, blob
    meta, pop, _ = membership()
    (OUT / "packed").mkdir(exist_ok=True)
    shards = json.loads((Q / "index.json").read_bytes())["shards"]
    for key, archive in [("core", O / "core.zip"), ("full", D / "mofdb.zip")]:
        blob = archive.read_bytes()
        allowed = set(pop[key])
        todo = [s for s in shards if s["file"].startswith(key + "-")]
        start = time.monotonic()
        with mp.get_context("fork").Pool(12, initializer=init) as pool:
            for i, _ in enumerate(pool.imap_unordered(build, todo)):
                if i % 20 == 0 or i + 1 == len(todo):
                    print(key, i + 1, len(todo), time.monotonic() - start)


if __name__ == "__main__":
    main()
