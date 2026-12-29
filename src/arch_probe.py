"""Frozen epoch-one transfer diagnosis, validation only. No hMOF scoring."""

import numpy as np
import torch

from arch_data import OUT, gpu, membership
from arch_mix import henry
from pore import pack
from q3data import C3, Q, graphs, sha, write
from q3metrics import metrics, partition, targets


def ridge(x, y, tr, va):
    x = (x - x[tr].mean(0)) / x[tr].std(0).clip(min=1e-6)
    k = x @ x[tr].T / x.shape[1]
    h = k[va] @ np.linalg.solve(k[tr] + 0.12 * np.eye(len(y[tr])), y[tr] - y[tr].mean()) + y[tr].mean()
    return metrics(y[va], h)


@torch.no_grad()
def main():
    from q3train import Multi

    info = gpu()
    _meta, _pop, folds = membership()
    report = {"gpu": info, "henry": henry()}
    print(report)
    file = Q / "full/epoch1.pt"
    assert sha(file.read_bytes()) == "ae6ae30bc7c9a11a8aac063cdc681ddfad3aef39d408a424d41196b5204b1aa7"
    net = Multi(C3)
    net.transfer(torch.load(file, map_location="cpu", weights_only=True))
    net.cuda().eval()
    d = {c: x for shard in graphs("core") for c, x in shard.items()}
    tr, va, _ = partition(folds[C3], 1)
    ids = tr + va
    t = targets(C3, ids)
    y = np.array([t[c] for c in ids], float)
    desc = np.stack([d[c][-1] for c in ids]).astype(float)
    latent = []
    net.head.register_forward_pre_hook(lambda m, args: latent.append(args[0].cpu().numpy()))
    z = []
    for i in range(0, len(ids), 8):
        z.append(net(pack([d[c] for c in ids[i : i + 8]], "cuda")).cpu().numpy())
    z = np.concatenate(z)
    latent = np.concatenate(latent).reshape(len(ids), -1).astype(float)
    for name, x in [
        ("geometry", desc),
        ("frozen", latent),
        ("combined", np.c_[latent / np.sqrt(latent.shape[1]), np.tile(desc, (1, 58))]),
    ]:
        report[name] = ridge(x, np.exp(y[:, 0]), slice(0, len(tr)), slice(len(tr), None))
    report.update(
        validation_fold=2,
        train_n=len(tr),
        val_n=len(va),
        true_log_median=np.nanmedian(y[: len(tr)], 0).tolist(),
        epoch1_zero_shot_log_median=np.median(z[: len(tr)], 0).tolist(),
        peak=torch.cuda.max_memory_reserved(),
    )
    write(OUT / "probe.json", report)
    print(report)


if __name__ == "__main__":
    main()
