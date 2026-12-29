"""Matched CO2 and N2 fusion training. No test predictions until checkpoint selection."""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from arch_coal import COLUMNS, NAMES, PARTS
from arch_data import OUT, gpu
from arch_net import pure
from arch_process_export import digest
from arch_unified import Unified
from arch_unified_data import ROOT, assemble, get_batch, get_split
from harness import restore, save
from q3data import write


def check_physics(pred, par, net):
    a, b, h = [x.double() for x in par]
    p = a.new_tensor([0.0, 1e-13, 0.01, 0.05, 0.09, 0.1, 0.5, 0.9, 1.0, 2.5, 5.0, 10.0, 100.0])
    q, heat = pure(a, b, h, p)
    k = (a * b).sum(2)
    bad = (q[:, :, 0] != 0) | (q.diff() < 0).any(2) | (heat <= 0).any(2) | (~torch.isfinite(q + heat)).any(2)
    bad |= (k <= 0) | ~torch.isclose(q[:, :, 1] / p[1], k, rtol=1e-5, atol=1e-10)
    bad |= (pure(a, b, h, p, -1e-5)[0] > q + 1e-8).any(2)
    check = torch.cat([v.flatten(1)[:, net.q_index] for v in pure(a, b, h, net.q_pressure.double())], 1)
    torch.testing.assert_close(pred.double(), check, rtol=1e-5, atol=5e-6)
    assert (
        not bad.any()
        and (pred > 0).all()
        and (pred[:, :5].diff() >= 0).all()
        and (pred[:, 5:7].diff() >= 0).all()
    )
    return {
        "gas_profiles": bad.numel(),
        "bad": int(bad.sum()),
        "pressure_bar": p.tolist(),
        "checks": "nonnegative loading, positive heat, thermal direction, zero intercept, positive analytical Henry and limiting slope, and monotone pressure response",
    }


def train(size):
    info = gpu()
    torch.set_num_threads(2)
    torch.manual_seed(1)
    torch.set_float32_matmul_precision("high")
    split, pop = get_split(size)
    ids = [c for group in split for c in group]
    folder = ROOT / f"unified_{size}"
    folder.mkdir(parents=True, exist_ok=False)
    spec = {
        "split": dict(zip(PARTS, split, strict=True)),
        "seed": 1,
        "columns": NAMES,
        "fold": 0,
        "graph_sha256": digest(ROOT / "full.json"),
        "features_sha256": digest(OUT / "full_arrays.npz"),
        "sources": {p.name: digest(p) for p in sorted(Path("src").glob("arch_unified*.py"))},
    }
    write(folder / "split.json", spec)
    fields, graph, label = assemble("full", ids, pop, "cuda")
    y = torch.as_tensor(label[: size + 200], device="cuda")
    assert y[:, :7].isfinite().all() and y[0].numel() == 14
    sd = torch.as_tensor(np.nanstd(label[:size], axis=0, dtype="d"), dtype=torch.float32, device="cuda")
    net = Unified(fields[0].shape[1]).cuda()
    params = sum(v.numel() for v in net.parameters())
    assert params <= 8000000
    padded = y.new_zeros((size, 28))
    padded[:, COLUMNS] = y[:size]
    net.calibrate(fields[0][:size], fields[1][:size], padded)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    live = list(net.parameters())
    slow = list(avg.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [v for v in live if v.ndim > 1], "weight_decay": 0.012},
            {"params": [v for v in live if v.ndim <= 1], "weight_decay": 0.0},
        ],
        fused=True,
        lr=0.001,
    )
    rng = np.random.default_rng(1)
    epochs, batch, peak = (48, 96, 0.0016) if size == 4996 else (20, 144, 0.00125)
    steps = math.ceil(size / batch)
    val_ix = np.arange(size, size + 200)
    ev_ix = val_ix + 200
    best = math.inf
    curve = []
    started = time.monotonic()

    @torch.no_grad()
    def evaluate(ix):
        res = []
        pars = []
        for block in np.array_split(ix, 4):
            out, sites = avg(*get_batch(fields, graph, block), details=True)
            res.append(out)
            pars.append(sites)
        return torch.cat(res), [torch.cat(v) for v in zip(*pars, strict=True)]

    def validate():
        z, _ = evaluate(val_ix)
        return float(((z[:, :7] - y[size:, :7]).abs() / sd[:7]).mean()), z

    print("fresh", params, size, epochs, batch, flush=True)
    for epoch in range(epochs):
        start = time.monotonic()
        order = rng.permutation(size)
        losses = []
        for j, left in enumerate(range(0, size, batch)):
            ix = order[left : left + batch]
            pct = (epoch * steps + j + 1) / (epochs * steps)
            lr = (
                peak
                * min(pct / 0.06, 1.0)
                * (0.04 + 0.96 * math.cos(max(pct - 0.06, 0) / 0.94 * math.pi / 2) ** 2)
            )
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            inputs = get_batch(fields, graph, ix)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(*inputs)
            loss = net.objective(z, y[torch.as_tensor(ix, device="cuda")], sd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(live, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(slow, live, 0.05 if size == 4996 else 0.022)
            losses.append(loss.detach())
            if j == 0 and epoch == 0:
                print("first batch", float(loss.detach()), torch.cuda.max_memory_reserved(), flush=True)
        val, _ = validate()
        loss = float(torch.stack(losses).mean())
        assert math.isfinite(loss + val)
        if val < best:
            best = val
            save(
                folder,
                {"state": avg.state_dict(), "epoch": epoch, "val": val, "seed": 1, "sd": sd, "size": size},
            )
        curve.append(
            {"epoch": epoch, "n": size, "loss": loss, "val": val, "seconds": time.monotonic() - start}
        )
        write(folder / "curve.json", curve)
        print(
            size,
            epoch + 1,
            curve[-1],
            "best",
            best,
            "peak_MiB",
            torch.cuda.max_memory_reserved() // 2**20,
            flush=True,
        )
    ck = restore(folder)
    avg.load_state_dict(ck["state"], strict=True)
    val, replay = validate()
    assert math.isclose(val, best, rel_tol=2e-5, abs_tol=1e-6)
    pred, par = evaluate(ev_ix)
    physics = check_physics(pred, par, avg)
    np.savez(
        folder / "pred.npz",
        ids=split[2],
        pred=pred.cpu().numpy(),
        validation=replay.cpu().numpy(),
        sites=torch.stack(par).cpu().numpy(),
    )
    report = {
        "kind": folder.name,
        "seed": 1,
        "sizes": list(map(len, split)),
        "params": params,
        "steps": epochs * steps,
        "epochs": epochs,
        "epoch": ck["epoch"],
        "best_val": best,
        "val_replay": val,
        "seconds": time.monotonic() - started,
        "split_sha256": digest(folder / "split.json"),
        "sha256": digest(folder / "best.pt"),
        "device": info,
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "initialization": "fresh parameters, no pretrained weights",
        "physics": physics,
        "selection": "standardized validation MAE, seven loadings",
        "optimizer": {"name": "AdamW, cosine with warmup and EMA", "peak": peak, "batch": batch},
    }
    write(folder / "fit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int, choices=[4996, 97862])
    train(parser.parse_args().size)
