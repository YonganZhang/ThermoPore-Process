"""Official pretrained SpbNet, all 14 CO2/N2 targets. Seed 1 on GPU 1 only."""

import json
import math

import numpy as np
import torch

from arch_coal import ROOT, inputs
from arch_data import gpu
from arch_process_export import digest
from baseline import Packed, Spb
from harness import restore
from q3data import write
from q3train import Data, L, Train, predict


class CoalTrain(Train):
    def validation_step(self, batch, batch_idx):
        x, y = batch
        z = self(x)
        if not torch.isfinite(z).all():
            raise FloatingPointError("nonfinite validation")
        self.errors.append((z[:, :7] - y[:, :7]).abs() / self.std[:7])


def main():
    info = gpu()
    torch.set_num_threads(2)
    _, split, _, y, spec = inputs()
    folder = ROOT / "spb_multi"
    folder.mkdir(parents=True, exist_ok=False)
    write(ROOT / "split.json", spec)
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
    m = CoalTrain(net, "independent", "spb_multi", y[:4996], folder, epochs)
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
    assert len(m.curve) == epochs and all(r["n"] == 4996 for r in m.curve)
    ck = restore(folder)
    m.net.load_state_dict(ck["state"], strict=True)
    assert ck["val"] == min(r["best_val"] for r in m.curve)
    replay = predict(m, dm, 1)
    val = float(np.mean(abs(replay[:, :7] - y[4996:5196, :7]) / ck["std"].numpy()[:7]))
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
        "split_sha256": digest(ROOT / "split.json"),
        "sha256": digest(folder / "best.pt"),
        "device": info,
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "initialization": "official SpbNet tensors.pt, fresh 14-output head",
        "objective": "Standardized smooth L1 on all observed targets, beta 0.3. Q3 AdamW cosine, 1e-5 peak, atom budget 2400, batch cap 8.",
    }
    write(folder / "fit.json", report)
    print(json.dumps(report), flush=True)
    assert math.isclose(val, ck["val"], rel_tol=0.005, abs_tol=1e-5)


if __name__ == "__main__":
    main()
