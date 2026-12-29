"""GPU-resident training and strict development-only OOF export."""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from arch_arrays import get
from arch_data import OUT, gpu, membership
from arch_net import MODES, PURE, PoreCavNet, binary, pure
from harness import restore, save
from q3data import sha, write
from q3metrics import C3, CH, metrics, partition


def prepare(task, pop, affinity=False):
    ids, values = get(task, pop)
    arr = [torch.as_tensor(a, device="cuda") for a in values]
    if affinity and task in PURE:
        from arch_affinity import anchor

        arr[3] = anchor(arr[0])
    return ids, tuple(arr)


def unpack(arr, i):
    return [t.index_select(0, i) for t in arr]


def forward_batch(net, arr, i):
    x, n, e, p, y = unpack(arr, i)
    return net(x, n, e, p), y


@torch.no_grad()
def check(net, arr, index):
    x, n, e, p, y = unpack(arr, index)
    if net.mode == "direct":
        z = net(x, n, e, p)
        if net.task == C3:
            bad = (z[:, 0] - z[:, 1] + z[:, 2]).abs() > 1e-5
        else:
            q = z[:, :14] if net.ispure else z
            groups = q.split([5, 5, 2, 2] if net.ispure else [3, 3], dim=1)
            bad = (q < 0).any(1) | torch.stack([(a.diff() < -1e-6).any(1) for a in groups]).any(0)
        return z, {"n": len(y), "bad": int(bad.sum()), "scope": "observed points only"}
    z, par = net(x, n, e, p, details=True)
    grid = torch.tensor(
        [0.0, 1.0e-13, 0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 100.0], device=x.device, dtype=torch.double
    )
    par = [v.double() for v in par]
    if net.ispure:
        a, b, h = par
        q, heat = pure(a, b, h, grid)
        k = (a * b).sum(2)
        hotter = pure(a, b, h, grid, -1.0e-5)[0]
        bad = (hotter > q + 1.0e-8).any(-1) | (heat < 0).any(-1) | ~torch.isfinite(heat).all(-1)
        emitted = torch.cat(
            [u.flatten(1).index_select(1, net.index) for u in pure(a, b, h, net.p.double())], 1
        )
    else:
        a, b = par
        q = binary(a, b, grid, net.feed.double())
        k = (a[:, None] * b * net.feed).sum(2)
        bad = (q.sum(1) > a.sum(1, keepdim=True) + 1.0e-7).any(-1, keepdim=True)
        if net.task == C3:
            kk = (a[:, None] * b).sum(2) * 1e-5
            emitted = torch.cat([kk[:, :1] / kk[:, 1:], kk], 1).log()
        else:
            emitted = binary(a, b, net.p.double(), net.feed.double()).flatten(1)
    bad = bad | (q[:, :, 0] != 0) | (q.diff() < -1e-8).any(-1) | ~torch.isfinite(q).all(-1) | (k <= 0)
    bad |= ~torch.isclose(q[:, :, 1] / grid[1], k, rtol=1e-5, atol=1e-10)
    bad |= (~torch.isclose(z.double(), emitted, rtol=1e-5, atol=3.0e-6)).any(1, keepdim=True)
    if bad.any():
        raise ValueError(("violations", int(bad.sum()), net.task, (z - emitted).abs().amax().item()))
    return z, {
        "n": bad.numel(),
        "bad": int(bad.sum()),
        "scope": "gas by structure, 11 pressures + reported outputs",
    }


def train(task, mode, seed, arr, split, folder, epochs=None):
    start = time.monotonic()
    torch.manual_seed(seed)
    tr, va, ev = split
    small = task in (C3, CH)
    batch = 96 if small else 1024
    epochs = epochs or (72 if small else 44)
    peak_lr = 0.002 if small else 0.003
    cls = PoreCavNet
    if task in PURE and arr[3].shape[1] == 8:
        from arch_affinity import AffinityNet

        cls = AffinityNet
    model = cls(task, mode, arr[0].shape[1]).cuda()
    count = sum(p.numel() for p in model.parameters())
    assert count < 12_000_000
    model.calibrate(arr[0][tr], arr[1][tr], arr[4][tr])
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    ema = list(avg.parameters())
    lr = torch.tensor(0.0001, device="cuda")
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
            {"params": [p for p in params if p.ndim != 1], "weight_decay": 0.015},
        ],
        lr=lr,
        capturable=True,
        fused=True,
    )

    def step():
        opt.zero_grad(set_to_none=True)
        z, y = forward_batch(model, arr, ii)
        loss = model.loss(z, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, params, 0.06 if small else 0.025)
        return loss.detach()

    iterations = math.ceil(len(tr) / batch)
    steps = iterations * epochs
    schedule = torch.arange(1, steps + 1, device="cuda") / steps
    rate = (
        peak_lr
        * (schedule / 0.06).clamp(max=1)
        * (0.05 + 0.95 * torch.cos(((schedule - 0.06) / 0.94).clamp(min=0) * math.pi / 2).square())
    )
    best = math.inf
    curve = []
    best_state = None
    epoch_best = None
    ii = torch.empty(batch, device="cuda", dtype=torch.long)
    replay = torch.cuda.CUDAGraph()
    for epoch in range(epochs):
        order = tr[torch.randperm(len(tr), device="cuda")]
        idx = torch.cat([order, order[: iterations * batch - len(tr)]]).view(iterations, batch)
        for j in range(iterations):
            step_id = epoch * iterations + j
            ii.copy_(idx[j])
            lr.copy_(rate[step_id])
            if step_id < 4:
                loss = step()
            else:
                if step_id == 4:
                    with torch.cuda.graph(replay, stream=torch.cuda.current_stream()):
                        loss = step()
                replay.replay()
        if epoch % 4 == 3 or epoch == epochs - 1:
            with torch.no_grad():
                if len(va):
                    z, y = forward_batch(avg, arr, va)
                    if task == C3:
                        err = (z[:, 0].exp() - y[:, 0].exp()).abs()
                    elif task == CH:
                        err = (z - y).abs()
                    else:
                        w = 14 if task in PURE else 6
                        err = (z[:, :w] - y[:, :w]).abs() / avg.target_std[:w]
                    score = float(err.nanmean())
                else:
                    score = float(epochs - epoch)
                value = float(loss)
                if not math.isfinite(score + value):
                    raise ValueError((score, value))
                if score < best:
                    best = score
                    best_state = copy.deepcopy(avg.state_dict())
                    epoch_best = epoch + 1
                curve.append((epoch + 1, value, score if len(va) else None))
    folder.mkdir(exist_ok=True, parents=True)
    save(folder, {"state": best_state, "epoch": epoch_best, "task": task, "mode": mode, "seed": seed})
    avg.load_state_dict(restore(folder)["state"], strict=True)
    report = {
        "task": task,
        "mode": mode,
        "seed": seed,
        "curve": curve,
        "epoch": epoch_best,
        "params": count,
        "steps": steps,
        "sizes": list(map(len, split)),
        "seconds": time.monotonic() - start,
        "peak_reserved": torch.cuda.max_memory_reserved(),
    }
    if len(ev):
        z, report["physics"] = check(avg, arr, ev)
        if not z.isfinite().all():
            raise ValueError("nonfinite")
        y = arr[-1][ev]
        if task == C3:
            z = z.exp()
            y = y.exp()
        report["mae"] = float((y[:, 0] - z[:, 0]).abs().nanmean())
        np.savez(folder / "pred.npz", z=z.cpu().numpy(), y=y.cpu().numpy(), idx=ev.cpu().numpy())
    write(folder / "fit.json", report)
    print(
        folder.relative_to(OUT),
        epoch_best,
        round(report["seconds"], 2),
        report.get("mae"),
        report.get("physics"),
    )
    return avg


def core_transfer(net, arr):
    with torch.no_grad():
        x, n, e, p, y = arr
        common = x[:, : net.mu.shape[0]]
        emb = net.encode(common, n, e)
        return torch.cat([x, emb], 1), n, e, p, y


def run(task, mode, seed, data, pop, folds, root, net=None, epochs=None):
    ids, arr = data
    if net is not None:
        arr = core_transfer(net, arr)
    lookup = {c: i for i, c in enumerate(ids)}
    splits = (
        [partition(folds[task], f) for f in range(5)]
        if task in (C3, CH)
        else [(pop["full"], [], []) if task == "full" else (pop["independent"], pop["val"], pop["test"])]
    )
    result = None
    for i, split in enumerate(splits):
        folder = root / task / str(i)
        tensor = tuple(
            torch.tensor([lookup[c] for c in group], device="cuda", dtype=torch.long) for group in split
        )
        result = train(task, mode, seed, arr, tensor, folder, epochs)
    if task != "full":
        parts = [np.load(root / task / str(i) / "pred.npz") for i in range(len(splits))]
        idx = np.concatenate([p["idx"] for p in parts])
        y, z = [np.vstack([p[k] for p in parts]) for k in ["y", "z"]]
        names = np.array(ids)[idx]
        assert len(set(names)) == len(names) and set(names) == set(ids if task in (C3, CH) else pop["test"])
        np.savez(root / task / "oof.npz", ids=names, y=y, pred=z)
        scores = []
        for a, b in zip(y.T, z.T):
            keep = np.isfinite(a)
            scores.append(metrics(a[keep], b[keep]))
        write(root / task / "metrics.json", scores)
        print(task, scores[0])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["full"])
    parser.add_argument("--affinity", action="store_true")
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    info = gpu()
    torch.set_num_threads(1)
    _, pop, folds = membership()
    tasks = [C3, CH] if args.scratch else [C3, CH, "full", "independent", "mix"]
    data = {k: prepare(k, pop, args.affinity) for k in tasks}
    root = OUT / args.name
    root.mkdir(exist_ok=True)
    write(
        root / "run.json",
        {
            "gpu": info,
            "args": vars(args),
            "hashes": {p.name: sha(p.read_bytes()) for p in Path("src").glob("arch_*.py")},
        },
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mode in args.modes:
            for seed in args.seeds:
                folder = root / mode / str(seed)

                def fit(task, net=None, mode=mode, seed=seed, folder=folder):
                    return run(task, mode, seed, data[task], pop, folds, folder, net, args.epochs)

                net = None if args.scratch else fit("full")
                fit(C3, net)
                fit(CH, net)
                if not args.scratch:
                    fit("independent")
                    if mode == "full":
                        fit("mix")


if __name__ == "__main__":
    main()
