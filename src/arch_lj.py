"""Structure-only low-discrepancy probes from periodic CIFs. No label access."""

import ctypes as ct
import itertools
import json
import multiprocessing as mp
import pickle
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from arch_data import OUT, gpu, membership
from q3data import C3, Q, sha, write


@lru_cache(None)
def offsets(key):
    return np.array(list(itertools.product(*(range(-n, n + 1) for n in key))), dtype="f")


def expand(x, c, cut):
    eps = cut * np.linalg.norm(np.linalg.inv(c), axis=0) + 1e-5
    shift = offsets(tuple(np.ceil(eps).astype(int)))
    f = x[None, :, :3] + shift[:, None, :]
    i, j = np.nonzero((abs(f - 0.5) <= 0.5 + eps).all(-1))
    return np.c_[f[i, j] @ c, np.sqrt(x[j, 3]), x[j, 4]].astype("f")


def pack(args):
    path, c3 = args
    for _ in range(300):
        if path.is_file():
            break
        time.sleep(1)
    ids, xyz, cells, *_ = pickle.loads(path.read_bytes())
    take = [i for i, c in enumerate(ids) if not c3 or c in selected]
    arr = [expand(xyz[i], cells[i], 13.55 if c3 else 12.0) for i in take]
    return (
        [ids[i] for i in take],
        np.concatenate(arr),
        np.cumsum([0] + list(map(len, arr)), dtype="i"),
        cells[take],
    )


def samples(power):
    from scipy.spatial.transform import Rotation
    from scipy.stats import qmc

    x = qmc.Sobol(6, scramble=True, seed=237).random_base2(power)
    a, u, v = x[:, 3], 2 * np.pi * x[:, 4], 2 * np.pi * x[:, 5]
    q = np.stack(
        [
            np.sqrt(1 - a) * np.sin(u),
            np.sqrt(1 - a) * np.cos(u),
            np.sqrt(a) * np.sin(v),
            np.sqrt(a) * np.cos(v),
        ],
        1,
    )
    axes = Rotation.from_quat(q).as_matrix()[:, :2].reshape(-1, 6)
    return np.c_[x[:, :3], axes].astype("f")


def summarize(y, c3):
    import torch

    # Bounded dimensionless Boltzmann moments and integrated energy histogram.
    x = (-y / 298.0).clamp(-45, 50)
    out = []
    for temp in [0.5, 0.8, 1.0, 1.2] if c3 else [0.55, 1.0, 1.55, 2.4]:
        v = x * temp
        m = torch.logsumexp(v, -1) - np.log(v.size(-1))
        p = v.softmax(-1)
        mean = (p * x).sum(-1)
        sd = (p * (x - mean[..., None]).square()).sum(-1).sqrt()
        out.extend([m, mean, sd])
        if c3:
            out.extend([m[:, 0:1] - m[:, 1:2], m[:, 0:1] - m[:, 2:3], m[:, 0:1] - m[:, 3:4]])
    out.append(x.amax(-1))
    for t in [-1, 1, 3, 6, 10, 14] if c3 else [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10]:
        out.append(torch.log1p(1000 * (x > t).float().mean(-1)))
    return torch.cat(out, 1)


def compute(fn, arr, start, cells, s, c3):
    import torch

    x = [torch.as_tensor(z, device="cuda").contiguous() for z in (arr, start, cells)]
    y = torch.empty((len(cells), 4 if c3 else 6, len(s)), device="cuda")
    args = [ct.c_void_p(t.data_ptr()) for t in [*x, s, y]]
    ret = fn(*args, len(s), len(cells), int(c3), ct.c_void_p(torch.cuda.current_stream().cuda_stream))
    if ret:
        raise RuntimeError(ret)
    return y


def main():
    global selected
    _meta, pop, _folds = membership()
    selected = set(pop[C3])
    shards = json.loads((Q / "index.json").read_bytes())["shards"]
    with mp.get_context("fork").Pool(5) as pool:
        import torch

        info = gpu()
        fn = ct.CDLL(str(OUT / "cache/lj.so")).insertion
        for key, c3, power in [("core", False, 15), ("core", True, 17), ("full", False, 13)]:
            name = "c3" if c3 else key
            start_time = time.monotonic()
            dest = OUT / ("lj_" + name + ".npz")
            if dest.exists():
                continue
            todo = [(OUT / "packed" / s["file"], c3) for s in shards if s["file"].startswith(key + "-")]
            s = torch.tensor(samples(power), device="cuda")
            feats = []
            all_ids = []
            for offset in range(0, len(todo), 16):
                for ids, xyz, idx, cell in pool.imap(pack, todo[offset : offset + 16]):
                    y = compute(fn, xyz, idx, cell, s, c3)
                    z = summarize(y, c3).cpu().numpy()
                    assert np.isfinite(z).all()
                    feats.append(z)
                    all_ids += ids
                    if len(feats) % 16 == 1 or len(feats) == len(todo):
                        print(
                            name,
                            len(feats),
                            len(todo),
                            len(all_ids),
                            round(time.monotonic() - start_time, 2),
                            torch.cuda.max_memory_reserved(),
                        )
            assert all_ids == pop[C3 if c3 else key]
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez(f, ids=all_ids, x=np.vstack(feats), power=power)
            tmp.replace(dest)
            write(
                dest.with_suffix(".json"),
                {
                    "gpu": info,
                    "n": len(all_ids),
                    "seconds": time.monotonic() - start_time,
                    "sha": sha(dest.read_bytes()),
                    "source": sha(Path("src/arch_lj.cu").read_bytes()),
                },
            )


if __name__ == "__main__":
    main()
