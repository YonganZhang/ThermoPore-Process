"""CPU replay from compact checkpoints, paired with independent target lookup."""

import numpy as np
import torch

from arch_affinity import AffinityNet, anchor
from arch_arrays import get
from arch_data import OUT, membership
from arch_net import MODES, PoreCavNet
from arch_train import check, core_transfer
from harness import restore
from q3data import C3, labels, write
from q3metrics import CH, COLS, partition, targets


def load(folder, task, mode, seed, anchored):
    ck = restore(folder)
    assert (ck["task"], ck["mode"], ck["seed"]) == (task, mode, seed)
    cls = AffinityNet if anchored and task in ("independent", "full") else PoreCavNet
    model = cls(task, mode, len(ck["state"]["mu"]))
    model.load_state_dict(ck["state"], strict=True)
    return model.eval()


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    _meta, pop, folds = membership()
    modes = ["transfer", "ablation", "affinity"]
    if (OUT / "affinity_ablation/no_heat/19/independent/oof.npz").is_file():
        modes.append("affinity_ablation")
    items = []
    hm = labels()
    for task in (C3, CH, "independent", "mix"):
        names, arr = get(task, pop)
        ix = {c: i for i, c in enumerate(names)}
        if task in (C3, CH):
            t = targets(task, names)
            y = np.stack([t[i] for i in names])
            splits = [partition(folds[task], i) for i in range(5)]
        else:
            keys = COLS if task == "independent" else [f"{g}_q_{p}" for g in ["Xe", "Kr"] for p in [1, 5, 10]]
            y = np.array([[hm[c].get(k, np.nan) for k in keys] for c in names], "f")
            splits = [(pop["independent"], pop["val"], pop["test"])]
        np.testing.assert_allclose(arr[-1], y, rtol=0.0, atol=0.0)
        raw = tuple(torch.from_numpy(v) for v in arr)
        for run in modes:
            anchored = run.startswith("affinity")
            for mode in MODES[1:] if run.endswith("ablation") else ["full"]:
                if task == "mix" and mode != "full":
                    continue
                for seed in [1, 7, 19]:
                    base = OUT / run / mode / str(seed)
                    inputs = raw
                    if task in (C3, CH):
                        encoder = load(base / "full/0", "full", mode, seed, anchored)
                        inputs = core_transfer(encoder, raw)
                    elif anchored and task == "independent":
                        inputs = (*raw[:3], anchor(raw[0]), raw[4])
                    oof = np.load(base / task / "oof.npz")
                    offset = 0
                    worst = 0.0
                    checked = 0
                    for i, (tr, _, ev) in enumerate(splits):
                        model = load(base / task / str(i), task, mode, seed, anchored)
                        train_idx = [ix[c] for c in tr]
                        torch.testing.assert_close(
                            model.mu, inputs[0][train_idx].mean(0), rtol=2.0e-5, atol=1.0e-5
                        )
                        assert list(oof["ids"][offset : offset + len(ev)]) == ev
                        j = torch.tensor([ix[c] for c in ev])
                        z, phys = check(model, inputs, j)
                        if task == C3:
                            z = z.exp()
                        saved = oof["pred"][offset : offset + len(ev)]
                        diff = np.abs(z.numpy() - saved)
                        worst = max(worst, float(diff.max()))
                        np.testing.assert_allclose(z.numpy(), saved, rtol=1.0e-4, atol=1.0e-5)
                        offset += len(ev)
                        checked += phys["n"]
                    items.append(
                        {
                            "task": task,
                            "mode": mode,
                            "run": run,
                            "seed": seed,
                            "rows": offset,
                            "checks": checked,
                            "max_abs": worst,
                        }
                    )
        print("replayed", task, len(items))
    report = {
        "items": items,
        "models": len(items),
        "n": sum(r["rows"] for r in items),
        "max_abs": max(r["max_abs"] for r in items),
    }
    write(OUT / "replay.json", report)
    print("verified", report["models"], report["n"], report["max_abs"])


if __name__ == "__main__":
    main()
