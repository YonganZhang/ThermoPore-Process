"""Independent public cross-family experiment. This module never reads the held-out MOF outcomes."""

import copy
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arch_data import gpu
from arch_net import positive, pure
from blind_freeze import A, B, X, create, digest, jsonfile, verify
from blind_inventory import CROSS
from harness import restore, save

EPOCHS = 72
BATCH = 256
WEIGHT = A / "unified/unified_97862/best.pt"
PATH = B / "cross_features.npz"
NAMES = ("unified", "lightgbm", "lightgbm_lj")


class Head(nn.Module):
    """Six sites. Low/high COF activities are relative, pressures for PPN are in bar."""

    def __init__(self, key, x, y):
        super().__init__()
        self.key = key
        self.register_buffer("mu", x.mean(0))
        self.register_buffer("sd", x.std(0).clamp_min(1e-5))
        self.register_buffer("ym", y.nanmean(0))
        self.register_buffer("ys", ((y - self.ym).square().nanmean(0)).sqrt().clamp_min(1e-5))
        self.register_buffer("offset", torch.linspace(-2, 2, 6, device=x.device))
        self.net = nn.Sequential(
            nn.Linear(x.shape[1], 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Dropout(0.07),
            nn.Linear(128, 18),
        )
        if key == "cof":
            self.ratio = nn.Parameter(torch.tensor(3.4))

    def forward(self, x, details=False):
        capacity, affinity, heat = self.net(((x - self.mu) / self.sd).clamp(-6, 6)).chunk(3, -1)
        if self.key == "zeolite":
            a = positive(0.54 + capacity) * self.ym[1] / 6
            b = affinity.clamp(-14, 14).exp()
            h = positive(0.54 + 0.25 * heat) * self.ym[0].abs()
        else:
            j = 0 if self.key == "cof" else 1
            a = positive(0.54 + capacity) * self.ym[j] / 3.6
            b = (affinity + self.offset - 3.4).clamp(-14, 14).exp()
            h = positive(0.54 + 0.3 * heat) * (self.ym[3].abs() if self.key == "cof" else 1.0)
        k = (a * b).sum(1)
        h0 = (a * b * h).sum(1) / k
        if self.key == "zeolite":
            result = torch.stack((h0, k), 1)
        elif self.key == "ppn":
            result = pure(a, b, h, x.new_tensor([1.0, 65.0]))[0]
        else:
            p = torch.stack([self.ratio.new_ones(()), 1 + self.ratio.clamp(-8, 8).exp()])
            q = pure(a, b, h, p)[0]
            # Unknown pressure and Henry unit scales. Tie logkh to the same slope,
            # using only the fold's training means for a constant log-unit offset.
            b0 = (self.offset - 3.4).exp().sum()
            logkh = k.log() + self.ym[1] - (self.ym[0] * b0 / 3.6).log()
            result = torch.stack((q[:, 1], logkh, q[:, 0], -h0), 1)
        return (result, (a, b, h)) if details else result


def arrays(key):
    with np.load(X / (key + "_data.npz")) as d:
        ids = d["ids"].tolist()
        y = d["y"]
        f = d["fold"]
        fam = d["family"]
        names = d["keys"].tolist()
    with np.load(PATH) as d:
        idx = {c: i for i, c in enumerate(d["ids"])}
        assert len(idx) == len(d["ids"]) == 20899
        x = d["x"][[idx[c] for c in ids]]
    assert np.isfinite(x).all() and x.shape == (len(ids), 299)
    assert len(set(ids)) == len(ids) and set(f) == set(range(5))
    return ids, x, y, f, fam, names


def partition(f, fam, i):
    tr, va, ev = (np.flatnonzero(k) for k in ((f != i) & (f != (i + 1) % 5), f == (i + 1) % 5, f == i))
    sets = [set(fam[ix]) for ix in (tr, va, ev)]
    assert sum(map(len, sets)) == len(set.union(*sets))
    return tr, va, ev


def train(key, x, y, split, folder):
    torch.manual_seed(1)
    tr, va, ev = [torch.tensor(k, device="cuda") for k in split]
    x = torch.as_tensor(x, dtype=torch.float32, device="cuda")
    # Supply labels of the inner training and validation sets only.
    yt, yv = [torch.as_tensor(y[k], dtype=torch.float32, device="cuda") for k in split[:2]]
    model = Head(key, x[tr], yt).cuda()
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    slow = list(avg.parameters())
    live = list(model.parameters())
    opt = torch.optim.AdamW(live, lr=0.002, weight_decay=0.015, fused=True)
    best = math.inf
    curve = []
    steps = math.ceil(len(tr) / BATCH)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(tr), device="cuda")
        for j, ix in enumerate(order.split(BATCH)):
            pct = (epoch * steps + j + 1) / (EPOCHS * steps)
            opt.param_groups[0]["lr"] = (
                0.002
                * min(1, pct / 0.06)
                * (0.04 + 0.96 * math.cos(max(0, pct - 0.06) / 0.94 * math.pi / 2) ** 2)
            )
            opt.zero_grad(set_to_none=True)
            z = model(x[tr[ix]])
            t = yt[ix]
            ok = t.isfinite()
            err = (z - t.nan_to_num()) / model.ys
            l = (
                F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.35, reduction="none")
                + 0.16 * err.square()
            )
            loss = ((l * ok).sum(0) / ok.sum(0).clamp_min(1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(live, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(slow, live, 0.06)
        if (epoch + 1) % 4 == 0:
            val = float(((avg(x[va]) - yv).abs() / avg.ys).nanmean(0).mean())
            assert math.isfinite(val)
            curve.append([epoch + 1, val])
            if val < best:
                best = val
                best_state = copy.deepcopy(avg.state_dict())
                chosen = epoch + 1
    save(folder, {"state": best_state, "epoch": chosen, "seed": 1, "key": key})
    avg.load_state_dict(restore(folder)["state"], strict=True)
    pred, sites = avg(x[ev], True)
    a, b, h = [v.double() for v in sites]
    grid = a.new_tensor([0.0, 1e-13, 0.001, 0.1, 1, 10, 65, 100])
    q, hp = pure(a, b, h, grid)
    bad = (
        (q[:, 0] != 0)
        | (q.diff() < 0).any(1)
        | (hp <= 0).any(1)
        | ~torch.isclose(q[:, 1] / grid[1], (a * b).sum(1), rtol=1e-5, atol=1e-10)
    )
    assert pred.isfinite().all()
    info = {
        "key": key,
        "sizes": list(map(len, split)),
        "epoch": chosen,
        "curve": curve,
        "sha256": digest(folder / "best.pt"),
        "bad": int(bad.sum()),
        "params": sum(p.numel() for p in live),
    }
    create(folder / "fit.json", info)
    return pred.cpu().numpy()


def trees(x, y, split, folder):
    from lightgbm import LGBMRegressor

    tr, _, ev = split
    folder.mkdir(parents=True, exist_ok=False)
    v = []
    for j in range(y.shape[1]):
        ii = tr[np.isfinite(y[tr, j])]
        model = LGBMRegressor(
            random_state=1, n_estimators=300, num_leaves=20, learning_rate=0.04, n_jobs=3, verbosity=-1
        )
        model.fit(x[ii], y[ii, j])
        model.booster_.save_model(str(folder / f"tree{j}.txt"))
        v.append(model.booster_.predict(x[ev], num_threads=3))
    return np.stack(v, 1)


def main(which):
    if which == "unified":
        info = gpu()
        torch.set_num_threads(2)
    else:
        assert which == "trees" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
        info = {}
    info.update(
        encoder=verify(WEIGHT),
        features=digest(PATH),
        folds=digest(X / "folds.csv"),
        code=digest(Path(__file__)),
    )
    assert info["features"] == jsonfile(X / "features.json")["file"]
    for key in CROSS:
        ids, x, y, f, fam, _names = arrays(key)
        for model in NAMES[:1] if which == "unified" else NAMES[1:]:
            root = X / "runs" / key / model
            pred = np.full_like(y, np.nan)
            for i in range(5):
                split = partition(f, fam, i)
                folder = root / str(i)
                z = (
                    train(key, x, y, split, folder)
                    if model == "unified"
                    else trees(x[:, : 11 if model == "lightgbm" else 166], y, split, folder)
                )
                pred[split[-1]] = z
                print(key, model, i, len(z), flush=True)
            assert np.isfinite(pred).all()
            np.savez(root / "oof.npz", ids=ids, fold=f, pred=pred)
    if which == "unified":
        info.update(peak=torch.cuda.max_memory_reserved())
    create(X / (which + "_run.json"), info)


if __name__ == "__main__":
    main(sys.argv[1])
