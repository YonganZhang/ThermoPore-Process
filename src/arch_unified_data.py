"""Flat periodic tensors on one device, with split-local offsets for every minibatch."""

import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from arch_coal import COLUMNS, inputs
from arch_coal import ROOT as MATCHED
from arch_data import OUT, membership
from arch_process_export import digest
from arch_unified_cache import CACHE, ROOT
from q3data import sha


def get_split(size):
    assert size in (4996, 97862)
    meta, pop, _ = membership()
    if size == 4996:
        _, split, _, _, spec = inputs()
        assert spec == json.loads((MATCHED / "split.json").read_bytes())
    else:
        split = [pop[k] for k in ("independent", "val", "test")]
    assert list(map(len, split)) == [size, 200, 200]
    for k in ("group", "sha256"):
        g = [{s for c in part for s in meta[c][k].split("|")} for part in split]
        assert len(set.union(*g)) == sum(map(len, g))
    return split, pop


def load_records(key, ids):
    wanted = set(ids)
    assert len(wanted) == len(ids)

    def read_one(s):
        buf = (CACHE / s["file"]).read_bytes()
        assert sha(buf) == s["sha256"]
        return {c: x for c, x in pickle.loads(buf).items() if c in wanted}

    index = json.loads((ROOT / (key + ".json")).read_bytes())
    g = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for part in pool.map(read_one, index["shards"]):
            assert g.keys().isdisjoint(part)
            g.update(part)
    assert g.keys() == wanted
    return [g[c] for c in ids]


class Flat:
    def __init__(self, records, device):
        self.device = device
        self.na = np.array([len(x[0]) for x in records])
        self.nc = np.array([len(x[-1]) for x in records])
        self.starts = [np.cumsum(v) - v for v in (self.na, self.nc)]
        self.data = [torch.as_tensor(np.concatenate(v), device=device) for v in zip(*records, strict=True)]
        print("Periodic graph", len(records), int(self.na.sum()), int(self.nc.sum()), flush=True)

    def batch(self, idx):
        a, c = self.na[idx], self.nc[idx]
        base = np.cumsum(a) - a
        batch = torch.as_tensor(np.stack([a, c]), device=self.device)

        def offsets(sizes, start):
            owner = np.repeat(np.arange(len(idx)), sizes)
            offset = np.cumsum(sizes) - sizes
            pos = np.arange(len(owner)) + (start[idx] - offset)[owner]
            return torch.as_tensor(np.stack([pos, base[owner], owner]), device=self.device)

        ai, ab, ao = offsets(a, self.starts[0])
        ci, cb, co = offsets(c, self.starts[1])
        z, nbr, vec, ac, u, f = self.data
        e = nbr.index_select(0, ai)
        e = torch.where(e >= 0, e + ab[:, None], -1)
        j = ac.index_select(0, ci) + cb[:, None]
        return (
            z.index_select(0, ai).long(),
            e,
            vec.index_select(0, ai),
            j,
            u.index_select(0, ci),
            f.index_select(0, ci),
            ao,
            co,
            batch[0],
            batch[1],
        )


def arrays(key, ids, pop, device):
    src = OUT / (key + "_arrays.npz")
    compressed = OUT / ("lj_" + key + ".npz")
    contract = json.loads(compressed.with_suffix(".json").read_bytes())
    assert digest(compressed) == contract["sha"]
    with np.load(src) as arr, np.load(compressed) as probes:
        assert list(arr["ids"]) == list(probes["ids"]) == pop[key]
        ix = {c: i for i, c in enumerate(pop[key])}
        ii = [ix[c] for c in ids]
        x, n, e = [arr[k][ii] for k in ("x", "n", "e")]
        np.testing.assert_array_equal(x[:, 22:166], probes["x"][ii])
        y = arr["y"][ii][:, COLUMNS] if key == "full" else None
    return tuple(torch.as_tensor(v, device=device) for v in (x, n, e)), y


def assemble(key, ids, pop, device):
    fields, y = arrays(key, ids, pop, device)
    graph = Flat(load_records(key, ids), device)
    return fields, graph, y


def get_batch(fields, graph, ix):
    b = torch.as_tensor(ix, device=graph.device)
    return *(v.index_select(0, b) for v in fields), graph.batch(ix)
