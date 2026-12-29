"""Label-independent, fixed predictions for all 277 structures. Never fit or choose a fold here."""

import pickle
from pathlib import Path

import numpy as np
import torch
from lightgbm import Booster

from arch_coal import COLUMNS, NAMES
from arch_data import gpu
from arch_eval import SEEDS
from arch_net import PoreCavNet
from arch_train import check
from arch_unified_data import get_batch
from arch_unified_train import check_physics
from baseline import Spb
from blind_features import encoder, graph, shards, tensor
from blind_freeze import (
    LOCK,
    A,
    B,
    D,
    H,
    Q,
    create,
    digest,
    jsonfile,
    now,
    sums,
    verify,
)
from harness import emit, read, restore
from inventory import sha
from q3metrics import C3, CH, COLS, columns
from q3spb import Grid

K3 = ["S_inf", "C3H8_Henry_298K", "C3H6_Henry_298K"]
MIX = [g + "_q_" + p for g in ("Xe", "Kr") for p in ("1", "5", "10")]
DIR = H / "predictions"
SEAL = H / "predictions.sha256"


class Grids(Grid):
    def __init__(self, ids):
        self.raw = {}
        hashes = jsonfile(H / "grid.json")
        assert set(hashes) == set(ids)
        for c in ids:
            buf = (B / "grids" / (c + ".pkl")).read_bytes()
            assert sha(buf) == hashes[c]
            self.raw[c] = pickle.loads(buf)

    def load(self, c):
        return self.raw[c]


def weights(model, path):
    used[path / "best.pt"] = verify(path / "best.pt")
    ck = restore(path)
    model.load_state_dict(ck["state"], strict=True)
    return model.eval().requires_grad_(False).cuda(), ck


def phys(task, x, path):
    return weights(PoreCavNet(task, "full", x.shape[1]), path)[0]


def physical(model, fields, prior, tag):
    x, n, e = fields
    z, report = check(model, (x, n, e, prior, prior), torch.arange(len(x), device="cuda"))
    checks[tag] = report
    return (z.exp() if model.task == C3 else z).cpu().numpy().astype(float)


def save(domain, model, ids, keys, z, seed=1):
    assert z.shape == (len(ids), len(keys)) and np.isfinite(z).all()
    path = DIR / domain / model
    path.mkdir(parents=True, exist_ok=False)
    kind = model if model in ("lightgbm", "spb_multi") else "porecavnet_" + model
    emit(
        path / "pred.csv",
        [
            {"sample_id": c, "task": k, "kind": kind, "seed": seed, "fold": 0, "prediction": float(z[i, j])}
            for i, c in enumerate(ids)
            for j, k in enumerate(keys)
        ],
    )
    print(domain, model, z.shape)


def mean(task, z):
    if task != C3:
        return np.mean(z, axis=0, dtype=float)
    # C3 physics heads share the paired Henry identity.
    k = np.exp(np.log(np.asarray(z)[:, :, 1:]).mean(0))
    return np.c_[k[:, 0] / k[:, 1], k]


def spb(task, ids, folder, count):
    net, ck = weights(Spb(count), folder)
    assert ck["std"].numel() == count
    z = []
    for left in range(0, len(ids), 4):
        batch = cache.batch(ids[left : left + 4], "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z.append(net(batch).float().cpu())
    pred = torch.cat(z) * ck["std"] + ck["mu"]
    return pred.numpy().astype(float)


def reference(task, ids, x):
    folders = [Q / "runs" / task / str(i) for i in range(5 if task != "independent" else 1)]
    trees = []
    deep = []
    for i, folder in enumerate(folders):
        hats = []
        for j in range(len(columns(task))):
            p = folder / "lightgbm" / f"tree{j}.txt"
            used[p] = verify(p)
            hats.append(Booster(model_file=str(p)).predict(x[:, :11], num_threads=2))
        trees.append(np.stack(hats, 1))
        root = A / "coal_4996" if task == "independent" else folder
        deep.append(
            spb(task, ids, root / "spb_multi", 14 if task == "independent" else 3 if task == C3 else 6)
        )
        print("reference fold", task, i)
    for label, values in (("lightgbm", trees), ("spb_multi", deep)):
        names = (
            (NAMES if task == "independent" else K3 if task == C3 else columns(task))
            if label == "spb_multi"
            else columns(task)
        )
        # Spb predicts three log targets independently. Retain the model's own ratio.
        z = np.mean(values, axis=0)
        if task == C3:
            z = np.exp(z)
        np.savez(DIR / f"{task}_{label}.npz", ids=ids, keys=names, raw=np.stack(values))
        save(
            "hmof" if task == "independent" else "core", label + ("_c3" if task == C3 else ""), ids, names, z
        )


@torch.no_grad()
def main():
    global used, checks, cache
    assert not SEAL.exists() and not (H / "opened.json").exists() and not DIR.exists()
    verify(LOCK)
    used = {D / "tensors.pt": verify(D / "tensors.pt")}
    checks = {}
    info = gpu()
    torch.set_num_threads(2)
    src = B / "blind_features.npz"
    assert digest(src) == jsonfile(H / "features.json")["file"]
    with np.load(src) as a:
        ids = list(a["ids"])
        x, n, e, lj = [a[k] for k in ("x", "n", "e", "c3")]
    assert set(ids) == {r["id"] for r in read(H / "ids.csv")} and len(ids) == 277
    hm, core = ids[:12], ids[12:]
    assert all(c.startswith("hMOF-") for c in hm)
    cache = Grids(ids)
    d = {k: v for blk in shards(False) for k, v in blk.items()}
    g = graph([d[c] for c in ids])
    fields = tensor((x, n, e))
    h = tuple(t[:12] for t in fields)
    c0, cn, ce = (t[12:] for t in fields)
    for sz in (4996, 97862):
        p = A / "unified" / f"unified_{sz}" / "best.pt"
        used[p] = verify(p)
    DIR.mkdir()
    for sz in (4996, 97862):
        enc = encoder(sz)
        z, par = enc(*get_batch(fields, g, np.arange(12)), details=True)
        name = f"unified_{sz}"
        checks[name] = check_physics(z, par, enc)
        save("hmof", name, hm, NAMES, z.cpu().numpy())
        np.savez(DIR / (name + "_sites.npz"), ids=hm, sites=torch.stack(par).cpu().numpy())
    latent = torch.cat(
        [enc.features(*get_batch(fields, g, i)) for i in np.array_split(np.arange(12, 277), 8)]
    )
    assert latent.isfinite().all() and latent.shape == (265, 128)
    p0 = h[0].new_zeros(12, 2)
    z = physical(phys("independent", h[0], A / "coal_4996/phys_4996"), h, p0, "phys_4996")
    save("hmof", "phys_4996", hm, NAMES, z[:, COLUMNS])
    transfer = A / "transfer/full"
    for task in ("independent", "mix"):
        members = []
        for seed in SEEDS:
            model = phys(task, h[0], transfer / str(seed) / task / "0")
            members.append(physical(model, h, p0, f"phys_{task}_{seed}"))
        name = "phys_97862" if task == "independent" else "phys_mix"
        keys = COLS if task == "independent" else MIX
        np.savez(DIR / (name + ".npz"), ids=hm, keys=keys, member=np.stack(members))
        save("hmof", name, hm, keys, members[0])
        save("hmof", name + "_ensemble", hm, keys, mean(task, members), -1)
    extra = {}
    for seed in SEEDS:
        encp = phys("full", c0, transfer / str(seed) / "full/0")
        extra[seed] = encp.encode(c0, cn, ce)
    for task in (CH, C3):
        if task == C3:
            base = torch.cat([c0, torch.as_tensor(lj, device="cuda")], 1)
            prior = lj[:, 30:32] + np.log(6.02214076e-4 / (8.314462618 * 298 * x[12:, 6:7]))
            prior = torch.as_tensor(prior, dtype=torch.float32, device="cuda")
        else:
            base = c0
            prior = c0.new_zeros(len(core), 2)
        for label in ("unified", "phys"):
            members = []
            for seed in SEEDS:
                xx = torch.cat([base, latent if label == "unified" else extra[seed]], 1)
                folder = (
                    (A / "unified" / ("core" if seed == 1 else f"core_extra/{seed}"))
                    if label == "unified"
                    else transfer / str(seed)
                )
                folds = []
                for f in range(5):
                    net = phys(task, xx, folder / task / str(f))
                    folds.append(physical(net, (xx, cn, ce), prior, f"{task}_{label}_{seed}_{f}"))
                members.append(folds)
            suffix = "_c3" if task == C3 else ""
            keys = K3 if task == C3 else columns(CH)
            np.savez(
                DIR / (label + "_core" + suffix + ".npz"), ids=core, keys=keys, member=np.asarray(members)
            )
            save("core", label + suffix, core, keys, mean(task, members[0]))
            save("core", label + "_ensemble" + suffix, core, keys, mean(task, np.concatenate(members)), -1)
    for task in ("independent", CH, C3):
        reference(task, hm if task == "independent" else core, x[:12] if task == "independent" else x[12:])
    assert len(checks) == 69 and all(r["bad"] == 0 for r in checks.values())
    create(H / "head_tests.json", checks)
    create(
        H / "inference.json",
        {
            "time": now(),
            "device": info,
            "peak": torch.cuda.max_memory_reserved(),
            "code": digest(Path(__file__)),
            "models": {str(p): v for p, v in sorted(used.items())},
            "primary": "Seed 1. Average five CoRE fold models, raw measurements for loadings. C3 geometric means in log space. Each physical selectivity is the ratio of geometric mean Henry constants. No clipping. Fold 0 in CSV denotes a single external split. Seed -1 is the supplementary 1/7/19 ensemble.",
        },
    )
    sums(
        SEAL,
        [p for p in DIR.rglob("*") if p.is_file()]
        + [
            H / v
            for v in (
                "head_tests.json",
                "inference.json",
                "grid.json",
                "features.json",
                "ids.csv",
                "overlap.csv",
                "freeze.json",
                "frozen.sha256",
                "support.json",
                "packed.json",
            )
        ],
    )
    print("SEALED", digest(SEAL), len(used))


if __name__ == "__main__":
    main()
