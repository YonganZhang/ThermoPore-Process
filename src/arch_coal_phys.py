"""Fit only the 14 selected outputs of the original Phys network, from scratch."""

import copy
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from arch_coal import COLUMNS, ROOT, inputs
from arch_data import OUT, gpu
from arch_net import PoreCavNet
from arch_process_export import digest
from arch_train import check
from harness import restore, save
from q3data import write

EPOCHS = 72
BATCH = 96


def objective(pred, y, sd):
    # Identical robust penalty and heat weight to arch_net. Skip missing heat targets.
    ok = y.isfinite()
    e = (pred - y.nan_to_num()) / sd
    cost = F.smooth_l1_loss(e, torch.zeros_like(e), beta=0.35, reduction="none") + 0.16 * e.square()
    return cost[:, :7].mean() + 0.32 * (cost[:, 7:] * ok[:, 7:]).mean()


def arrays(ii, y, device):
    with np.load(OUT / "full_arrays.npz") as data:
        x, n, e = [torch.as_tensor(data[k][ii], device=device) for k in ("x", "n", "e")]
    p = torch.zeros(len(ii), 2, device=device)
    return x, n, e, p, torch.as_tensor(y, device=device)


def initialize(arr, ntrain):
    x, n, _, _, y = arr
    model = PoreCavNet("independent", "full", x.shape[1]).to(x.device)
    # Calibration buffers have 28 slots. Unused gas slots receive no labels or gradients.
    calibration = torch.zeros((ntrain, 28), device=x.device)
    calibration[:, COLUMNS] = y[:ntrain]
    model.calibrate(x[:ntrain], n[:ntrain], calibration)
    return model


def main():
    info = gpu()
    torch.set_num_threads(1)
    _, split, ii, y, spec = inputs()
    assert json.loads((ROOT / "split.json").read_bytes()) == spec
    folder = ROOT / "phys_4996"
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(1)
    arr = arrays(ii, y, "cuda")
    train = len(split[0])
    va = slice(train, train + len(split[1]))
    model = initialize(arr, train)
    assert sum(p.numel() for p in model.parameters()) == 71272
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    ema = list(avg.parameters())
    keep = torch.tensor(COLUMNS, device="cuda")
    sd = model.target_std.index_select(0, keep)
    opt = torch.optim.AdamW(
        [
            {"params": [v for v in params if v.ndim == 1], "weight_decay": 0.0},
            {"params": [v for v in params if v.ndim != 1], "weight_decay": 0.015},
        ],
        lr=0.002,
        fused=True,
    )
    steps = math.ceil(train / BATCH)
    curve = []
    best = math.inf

    @torch.no_grad()
    def validate():
        z = avg(*(v[va] for v in arr[:4])).index_select(1, keep)
        return z, float(((z[:, :7] - arr[-1][va, :7]).abs() / sd[:7]).mean())

    for epoch in range(EPOCHS):
        order = torch.randperm(train, device="cuda")
        for j, ix in enumerate(order.split(BATCH)):
            t = (epoch * steps + j + 1) / (steps * EPOCHS)
            lr = (
                0.002
                * min(t / 0.06, 1.0)
                * (0.05 + 0.95 * math.cos(max(t - 0.06, 0) / 0.94 * math.pi / 2) ** 2)
            )
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            z = model(*(v.index_select(0, ix) for v in arr[:4])).index_select(1, keep)
            loss = objective(z, arr[-1].index_select(0, ix), sd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema, params, 0.06)
        _, val = validate()
        assert math.isfinite(val)
        curve.append({"epoch": epoch, "n": train, "val": val})
        if val < best:
            best = val
            save(folder, {"epoch": epoch, "state": avg.state_dict(), "val": val, "seed": 1})
        if epoch % 8 == 7:
            print(epoch + 1, best, flush=True)
    write(folder / "curve.json", curve)
    ck = restore(folder)
    avg.load_state_dict(ck["state"], strict=True)
    replay, val = validate()
    assert math.isclose(val, best, rel_tol=1e-5, abs_tol=1e-7)
    ev = torch.arange(va.stop, len(ii), device="cuda")
    z, physics = check(avg, arr, ev)
    pred = z.index_select(1, keep).cpu().numpy()
    assert pred.shape == (200, 14) and np.isfinite(pred).all() and (pred > 0).all()
    np.savez(folder / "pred.npz", ids=split[2], pred=pred, validation=replay.cpu().numpy())
    report = {
        "seed": 1,
        "kind": "phys_4996",
        "epochs": EPOCHS,
        "params": 71272,
        "steps": steps * EPOCHS,
        "epoch": ck["epoch"],
        "best_val": best,
        "val_replay": val,
        "seconds": time.monotonic() - started,
        "split_sha256": digest(ROOT / "split.json"),
        "sha256": digest(folder / "best.pt"),
        "device": info,
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "initialization": "random, no transferred weights",
        "objective": "Standardized smooth L1 plus 0.16 squared residual, Qst weight 0.32, AdamW cosine 0.002 peak, batch 96, EMA 0.06.",
        "physics": physics,
    }
    write(folder / "fit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
