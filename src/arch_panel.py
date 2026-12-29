"""CPU-only reproduction on the small, fixed CO2 pilot split and its exact ten labels."""

import copy
import json
import math

import numpy as np
import torch

from arch_affinity import AffinityNet, anchor
from arch_arrays import get
from arch_data import OUT, membership
from arch_eval import KEYS, score
from arch_net import pure
from arch_stats import draws, paired_p, resample
from harness import emit, read, restore, save
from q3data import O, sha, write
from q3metrics import COLS, metrics

# Retain CO2 only. No other labels enter training, calibration or model selection.
COL = list(range(5)) + list(range(14, 19))
DEST = OUT / "co2_small_7"


def inputs():
    meta, pop, _ = membership()
    raw = (O / "pilot.json").read_bytes()
    assert sha(raw) == "61a225b6201537b62fa0155f97535b441a35f98ba115393985b3066c958592f0"
    tr, va, ev = json.loads(raw)["A"]
    assert len(set(tr)) == len(tr) == 1600 and set(tr) <= set(pop["independent"])
    assert va == pop["val"] and ev == pop["test"]
    ids, arr = get("independent", pop)
    index = {c: i for i, c in enumerate(ids)}
    ix = [index[c] for c in tr + va + ev]
    x, n, e = [torch.from_numpy(v[ix]) for v in arr[:3]]
    co2 = torch.from_numpy(arr[-1][ix][:, COL])
    assert co2.isfinite().all()
    y = torch.zeros(len(ix), 28)
    y[:, COL] = co2
    return ev, np.array([meta[c]["group"] for c in ev]), (x, n, e, anchor(x), y)


def references(ids, y):
    refs = {}
    keys = [(c, k) for c in ids for k in COLS[:5]]
    for kind in ("spb_multi", "lightgbm", "pore", "direct"):
        base = O / "runs/A/7-0" / kind
        if kind == "spb_multi":
            h = json.loads((base / "training.json").read_bytes())
            assert h["params"] == 153337245 and h["seed"] == 7 and h["task"] == "A"
        for filename, col in (("truth.csv", "truth"), ("pred.csv", "prediction")):
            rows = read(base / filename)
            assert all(int(r["seed"]) == 7 for r in rows)
            table = {(r["sample_id"], r["task"]): float(r[col]) for r in rows}
            assert len(table) == len(keys) == len(rows) and set(table) == set(keys)
            x = np.array([table[k] for k in keys]).reshape(-1, 5)
            assert np.isfinite(x).all()
            if col == "truth":
                np.testing.assert_allclose(y, x, rtol=1.0e-6, atol=1.0e-7)
            else:
                refs[kind] = x
    return refs


def subset(arr, idx):
    return [v[idx] for v in arr]


def loss(model, z, y):
    # The output shape stays fixed to reuse the affinity checkpoint format.
    # Only the CO2 outputs and heat are used.
    e = (z[:, COL] - y[:, COL]) / model.target_std[COL]
    p = (
        torch.nn.functional.smooth_l1_loss(e, torch.zeros_like(e), beta=0.35, reduction="none")
        + 0.16 * e.square()
    )
    scale = 0.1 * model.target_std[:5].clamp_min(0.0001)
    rel = (torch.log1p(z[:, :5] / scale) - torch.log1p(y[:, :5] / scale)).abs()
    return p[:, :5].mean() + 0.32 * p[:, 5:].mean() + 0.14 * rel.mean()


def fit(arr):
    torch.manual_seed(7)
    model = AffinityNet("independent", "full", arr[0].shape[1])
    model.calibrate(arr[0][:1600], arr[1][:1600], arr[-1][:1600])
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
            {"params": [p for p in model.parameters() if p.ndim != 1], "weight_decay": 0.015},
        ]
    )
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    best = math.inf
    vx, vn, ve, vp, vy = subset(arr, slice(1600, 1800))
    epochs = 72
    history = []
    for epoch in range(epochs):
        for j, idx in enumerate(torch.randperm(1600).split(96)):
            x, n, e, p, y = subset(arr, idx)
            t = (epoch * 17 + j + 1) / (epochs * 17)
            rate = (
                0.002
                * min(t / 0.06, 1)
                * (0.05 + 0.95 * math.cos(max(0, (t - 0.06) / 0.94) * math.pi / 2) ** 2)
            )
            for group in opt.param_groups:
                group["lr"] = rate
            opt.zero_grad(set_to_none=True)
            z = model(x, n, e, p)
            err = loss(model, z, y)
            err.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(avg.parameters()), list(model.parameters()), 0.06)
        with torch.no_grad():
            val = float((avg(vx, vn, ve, vp)[:, :3] - vy[:, :3]).abs().mean())
        history.append(val)
        if val < best:
            best = val
            save(DEST, {"epoch": epoch, "seed": 7, "val": val, "state": avg.state_dict()})
    ck = restore(DEST)
    avg.load_state_dict(ck["state"], strict=True)
    with torch.no_grad():
        val = float((avg(vx, vn, ve, vp)[:, :3] - vy[:, :3]).abs().mean())
    assert val == best == ck["val"]
    return avg, {
        "epochs": epochs,
        "best": ck["epoch"],
        "val": val,
        "history": history,
        "params": sum(p.numel() for p in avg.parameters()),
    }


@torch.no_grad()
def predict(model, arr):
    x, n, e, p, _y = subset(arr, slice(1800, None))
    z, par = model(x, n, e, p, details=True)
    a, b, h = [v[:, 0:1].double() for v in par]
    ps = torch.tensor([0.0, 1e-13, 0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 100.0], dtype=torch.double)
    q, heat = pure(a, b, h, ps)
    assert (
        torch.isfinite(q + heat).all()
        and (heat > 0).all()
        and (q.diff() >= 0).all()
        and (q[:, :, 0] == 0).all()
    )
    assert (pure(a, b, h, ps, -1e-5)[0] <= q + 1.0e-8).all()
    torch.testing.assert_close(q[:, :, 1] / ps[1], (a * b).sum(2), rtol=1.0e-5, atol=1.0e-10)
    keep = [2, 3, 4, 5, 7]
    for v, expected in [(q, z[:, :5]), (heat, z[:, 14:19])]:
        torch.testing.assert_close(v[:, 0, keep], expected.double(), rtol=1.0e-5, atol=1.0e-6)
    return z[:, :5].numpy(), z[:, 14:19].numpy(), [v[:, 0].numpy() for v in (a, b, h)]


def audit(directory):
    """Evaluate raw and monotonically projected curves without tuning on truth."""
    from scipy.optimize import isotonic_regression

    data = np.load(directory / "aligned.npz")
    p = np.array([0.01, 0.05, 0.1, 0.5, 2.5])
    a, b, h = [data[k][:, :, None] for k in ("a", "b", "h")]
    z = b * p
    w = a * b / (1 + z) ** 2
    np.testing.assert_allclose((a * z / (1 + z)).sum(1), data["pred"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose((w * h).sum(1) / w.sum(1), data["heat"], rtol=1e-5, atol=1e-6)
    rows = []
    curves = {}
    for key in ("pred", "spb_multi", "lightgbm", "direct", "pore"):
        raw = data[key].astype(float)
        projected = np.maximum(0.0, np.stack([isotonic_regression(row).x for row in raw]))
        curves[key] = projected
        for stage, v in [("raw", raw), ("isotonic", projected)]:
            negative = (v < 0).any(1)
            decreasing = (np.diff(v, axis=1) < -1e-6).any(1)
            rows.append(
                dict(
                    model="affinity_7" if key == "pred" else key,
                    stage=stage,
                    n=len(v),
                    negative=int(negative.sum()),
                    decreasing=int(decreasing.sum()),
                    either=int((negative | decreasing).sum()),
                    **dict(zip(KEYS, score(data["y"], v))),
                )
            )
    emit(directory / "monotonicity.csv", rows)
    np.savez(directory / "projected.npz", ids=data["ids"], **curves)


def main():
    torch.set_num_threads(1)
    ids, family, arr = inputs()
    model, fit_stats = fit(arr)
    pred, heat, sites = predict(model, arr)
    y = arr[-1][1800:, :5].numpy().astype(float)
    refs = references(ids, y)
    np.savez(
        DEST / "aligned.npz",
        ids=ids,
        family=family,
        y=y,
        pred=pred,
        heat=heat,
        a=sites[0],
        b=sites[1],
        h=sites[2],
        **refs,
    )
    rows = []
    comparisons = []
    w, groups = draws(family, np.zeros(len(y)), 2000)
    for label, width in [("low3", 3), ("all5", 5)]:
        t = y[:, :width]
        ours = pred[:, :width].astype(float)
        boot = resample(t, ours, w)
        for kind, v in {"affinity_7": pred, **refs}.items():
            z = v[:, :width].astype(float)
            m = score(t, z)
            rows.append(dict(scope=label, model=kind, **dict(zip(KEYS, m))))
            if kind == "affinity_7":
                continue
            sign = np.array([1, -1, 1, 1])
            delta = (m - score(t, ours)) * sign
            ci = np.quantile((resample(t, z, w) - boot) * sign, [0.025, 0.975], axis=0)
            diff = np.mean(abs(z - t) - abs(ours - t), axis=1)
            p = paired_p(np.bincount(groups, weights=diff) / np.bincount(groups))
            for j, key in enumerate(KEYS):
                comparisons.append(
                    {
                        "scope": label,
                        "baseline": kind,
                        "metric": key,
                        "gain": delta[j],
                        "low": ci[0, j],
                        "high": ci[1, j],
                        "family_mae_p": p if j == 0 else None,
                    }
                )
    emit(DEST / "macro.csv", rows)
    emit(DEST / "gains.csv", comparisons)
    emit(
        DEST / "targets.csv",
        [
            dict(model=k, target=COLS[j], **metrics(y[:, j], v[:, j]))
            for k, v in {"affinity_7": pred, **refs}.items()
            for j in range(5)
        ],
    )
    emit(
        DEST / "curves.csv",
        [
            dict(
                sample_id=c,
                group=family[i],
                target=COLS[j],
                truth=y[i, j],
                affinity_7=pred[i, j],
                **{k: v[i, j] for k, v in refs.items()},
            )
            for i, c in enumerate(ids)
            for j in range(5)
        ],
    )
    write(
        DEST / "run.json",
        {
            "seed": 7,
            "train": 1600,
            "val": 200,
            "eval": 200,
            "groups": len(set(family)),
            "labels": [COLS[j] for j in COL],
            "physics_bad": 0,
            "physics_checked": 200,
            "fit": fit_stats,
            "sha256": sha((DEST / "best.pt").read_bytes()),
        },
    )
    audit(DEST)
    print(rows)


if __name__ == "__main__":
    main()
