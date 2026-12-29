"""4B small-budget versions of arch_coal_spb, arch_coal_phys and arch_unified_train.
Only the subset and output location change. Reuse the 4996 neural endpoints externally.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path
import torch
import numpy as np
from arch_data import OUT, gpu
from arch_coal import COLUMNS, NAMES, PARTS
from harness import save, restore
from supp4b import RUN, write, digest, subset, data


def spb(n):
    from arch_coal_spb import CoalTrain, Packed, Spb, L, Data, predict
    info = gpu()
    torch.set_num_threads(2)
    split, _, y, spec = data(n)
    folder = RUN / f"spb_multi_{n}"
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "split.json", spec)
    cache = Packed("CO2")
    ids = [c for part in split for c in part]
    features = {c: (range(int(cache.count[cache.index[c]])),) for c in ids}
    assert all(len(v[0]) > 0 for v in features.values())
    labels = dict(zip(ids, y, strict=True))
    L.seed_everything(1, workers=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net = Spb(14)
    count = sum(v.numel() for v in net.parameters())
    assert count == 153332628 + 13 * 513
    epochs = 20
    m = CoalTrain(net, "independent", "spb_multi", y[:n], folder, epochs)
    dm = Data(features, labels, split, True, cache)
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        max_epochs=epochs,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        gradient_clip_val=1.0,
        num_sanity_val_steps=0,
        default_root_dir=str(folder),
    )
    trainer.fit(m, datamodule=dm)
    assert len(m.curve) == epochs and all(r["n"] == n for r in m.curve)
    ck = restore(folder)
    m.net.load_state_dict(ck["state"], strict=True)
    assert ck["val"] == min(r["best_val"] for r in m.curve)
    replay = predict(m, dm, 1)
    val = float(np.mean(abs(replay[:, :7] - y[n:n+200, :7]) / ck["std"].numpy()[:7]))
    pred = predict(m, dm, 2)
    assert pred.shape == (200, 14) and np.isfinite(pred).all()
    np.savez(folder / "pred.npz", ids=split[2], pred=pred, validation=replay)
    report = {
        "seed": 1,
        "kind": "spb_multi",
        "epochs": epochs,
        "params": count,
        "steps": trainer.global_step,
        "epoch": ck["epoch"],
        "best_val": ck["val"],
        "val_replay": val,
        "split_sha256": digest(folder / "split.json"),
        "sha256": digest(folder / "best.pt"),
        "device": info,
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "initialization": "official SpbNet tensors.pt, fresh 14-output head",
        "objective": "Standardized smooth L1 on all observed targets, beta 0.3. Q3 AdamW cosine, 1e-5 peak, atom budget 2400, batch cap 8.",
    }
    write(folder / "fit.json", report)
    print(json.dumps(report), flush=True)
    assert math.isclose(val, ck["val"], rel_tol=0.005, abs_tol=1e-5)


def phys(n):
    from arch_coal_phys import arrays, initialize, objective, check, BATCH, EPOCHS
    info = gpu()
    torch.set_num_threads(1)
    split, ii, y, spec = data(n)
    folder = RUN / f"phys_{n}"
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "split.json", spec)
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
        "kind": folder.name,
        "epochs": EPOCHS,
        "params": 71272,
        "steps": steps * EPOCHS,
        "epoch": ck["epoch"],
        "best_val": best,
        "val_replay": val,
        "seconds": time.monotonic() - started,
        "split_sha256": digest(folder / "split.json"),
        "sha256": digest(folder / "best.pt"),
        "device": info,
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "initialization": "random, no transferred weights",
        "objective": "Standardized smooth L1 plus 0.16 squared residual, Qst weight 0.32, AdamW cosine 0.002 peak, batch 96, EMA 0.06.",
        "physics": physics,
    }
    write(folder / "fit.json", report)
    print(report, flush=True)


def unified(size):
    from arch_unified_train import ROOT, Unified, assemble, get_batch, check_physics
    info = gpu()
    torch.set_num_threads(2)
    torch.manual_seed(1)
    torch.set_float32_matmul_precision("high")
    split, pop = subset(size)
    ids = [c for group in split for c in group]
    folder = RUN / f"unified_{size}"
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
    epochs, batch, peak = 48, 96, 0.0016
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
                torch._foreach_lerp_(slow, live, 0.05)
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
    p = argparse.ArgumentParser()
    models = dict(spb_multi=spb, phys=phys, unified=unified)
    p.add_argument("model", choices=models)
    p.add_argument("size", type=int, choices=[500,1000,2000])
    args = p.parse_args()
    models[args.model](args.size)
