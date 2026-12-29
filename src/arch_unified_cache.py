"""Repack the permitted periodic displacement graphs. All features are label-free."""

import json
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np

from arch_data import OUT, membership
from arch_process_export import digest
from q3data import Q, sha, write

ROOT = OUT / "unified"
CACHE = ROOT / "graphs"
K = 12


def compress(record):
    z, edges, v, ac, u, c, _, _, _ = record
    assert np.all(edges[1:, 0] >= edges[:-1, 0]) and z.min() > 0 and z.max() < 119
    i, j = edges.T
    counts = np.bincount(i, minlength=len(z))
    r = np.arange(len(i)) - (np.cumsum(counts) - counts)[i]
    keep = r < K
    dst = np.full((len(z), K), -1, np.int32)
    vec = np.zeros((len(z), K, 3), np.float32)
    dst[i[keep], r[keep]] = j[keep]
    vec[i[keep], r[keep]] = v[keep]
    d = np.linalg.norm(vec, axis=-1)
    assert ((np.diff(d, axis=1) >= -1e-5) | (dst[:, 1:] < 0)).all()
    # Include every cavity, with the original 12 closest periodic atom images.
    assert np.array_equal(ac[:, 1], np.repeat(np.arange(len(c)), 12))
    return z.astype("i2"), dst, vec, ac[:, 0].reshape(-1, 12).astype("i4"), u.reshape(-1, 12, 3), c


def cache_one(s):
    out = CACHE / s["file"]
    if out.exists() and out.with_suffix(".json").exists():
        rec = json.loads(out.with_suffix(".json").read_bytes())
        assert rec["source"] == s["sha256"] and rec["sha256"] == digest(out)
        return rec
    raw = (Q / "graphs" / s["file"]).read_bytes()
    assert sha(raw) == s["sha256"]
    data = pickle.loads(raw)
    records = {c: compress(x) for c, x in data.items() if c in allowed}
    tmp = out.with_suffix(".part")
    tmp.write_bytes(pickle.dumps(records, protocol=5))
    tmp.replace(out)
    rec = {
        "file": out.name,
        "n": len(records),
        "atoms": sum(len(t[0]) for t in records.values()),
        "cavities": sum(len(t[-1]) for t in records.values()),
        "source": s["sha256"],
        "sha256": digest(out),
    }
    write(out.with_suffix(".json"), rec)
    return rec


def main():
    global allowed
    _, pop, _ = membership()
    allowed = {c for k in ("independent", "val", "test", "core") for c in pop[k]}
    CACHE.mkdir(parents=True, exist_ok=True)
    shards = json.loads((Q / "index.json").read_bytes())["shards"]
    t = time.monotonic()
    with mp.get_context("fork").Pool(10) as pool:
        for key, n in [("full", 98262), ("core", 3244)]:
            done = []
            for info in pool.imap_unordered(
                cache_one, [s for s in shards if s["file"].startswith(key + "-")]
            ):
                done.append(info)
                if len(done) % 50 == 0:
                    print(key, len(done), round(time.monotonic() - t, 1))
            assert sum(r["n"] for r in done) == n
            index = {
                "shards": sorted(done, key=lambda r: r["file"]),
                "n": n,
                "k": K,
                "atoms": sum(r["atoms"] for r in done),
                "cavities": sum(r["cavities"] for r in done),
                "implementation": digest(Path(__file__)),
            }
            write(ROOT / (key + ".json"), index)
            print(key, n, index["atoms"], index["cavities"], time.monotonic() - t)


if __name__ == "__main__":
    main()
