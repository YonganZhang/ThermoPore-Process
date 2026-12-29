"""Additional CoRE readout initializations with the same precomputed, frozen encoder."""

import json
from pathlib import Path

import numpy as np
import torch

from arch_data import OUT, gpu, membership
from arch_eval import SEEDS
from arch_fusion_core import DEST, SOURCE
from arch_process_export import digest
from arch_train import prepare, run
from arch_unified_cache import ROOT
from q3data import C3, Q, write
from q3metrics import CH

EXTRA = ROOT / "core_extra"


def main():
    device = gpu()
    torch.set_num_threads(1)
    meta, pop, folds = membership()
    original = json.loads((DEST / "run.json").read_bytes())
    assert original["features"] == digest(DEST / "features.npz")
    assert original["folds"] == digest(Q / "folds.json")
    assert original["source_checkpoint"] == digest(SOURCE / "best.pt")
    assert original["lj_c3"] == digest(OUT / "lj_c3.npz")
    assert original["core_arrays"] == digest(OUT / "core_arrays.npz")
    assert SEEDS == (1, 7, 19) and original["seed"] == 1
    with np.load(DEST / "features.npz") as d:
        assert list(d["ids"]) == pop["core"]
        lookup = {c: i for i, c in enumerate(d["ids"])}
        latent = torch.as_tensor(d["features"], device="cuda")
    data = {}
    for task in (C3, CH):
        ids, (x, n, e, p, y) = prepare(task, pop)
        assert ids == pop[task] and all(meta[c]["role"] == "dev" for c in ids)
        xx = torch.cat([x, latent[[lookup[c] for c in ids]]], 1)
        data[task] = ids, (xx, n, e, p, y)
    EXTRA.mkdir(exist_ok=False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for seed in SEEDS[1:]:
            for task in (C3, CH):
                net = run(task, "full", seed, data[task], pop, folds, EXTRA / str(seed))
                assert sum(p.numel() for p in net.parameters()) == original[task]
    stream.synchronize()
    summary = {
        "device": device,
        "peak_reserved": torch.cuda.max_memory_reserved(),
        "encoder_seed": 1,
        "readout_seeds": list(SEEDS),
        "script": digest(Path(__file__)),
        "base": digest(DEST / "run.json"),
        "params_shared_encoder_plus_three_readout_pairs": original["encoder_and_pure_head"]
        + len(SEEDS) * (original[C3] + original[CH]),
    }
    assert summary["params_shared_encoder_plus_three_readout_pairs"] <= 8000000
    write(EXTRA / "run.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
