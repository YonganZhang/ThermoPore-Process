"""Transfer the frozen unified encoder to disjoint CoRE families, with seed-1 fold-local readouts."""

import json
from pathlib import Path

import numpy as np
import torch

from arch_data import OUT, gpu, membership
from arch_process_export import digest
from arch_train import prepare, run
from arch_unified import Unified
from arch_unified_data import ROOT, assemble, get_batch
from harness import restore
from q3data import C3, Q, write
from q3metrics import CH, partition

SOURCE = ROOT / "unified_97862"
DEST = ROOT / "core"


@torch.no_grad()
def embedding(pop):
    report = json.loads((SOURCE / "fit.json").read_bytes())
    assert report["sizes"] == [97862, 200, 200] and report["sha256"] == digest(SOURCE / "best.pt")
    assert report["physics"]["bad"] == 0
    ck = restore(SOURCE)
    net = Unified(171).cuda().eval().requires_grad_(False)
    net.load_state_dict(ck["state"], strict=True)
    assert ck["size"] == 97862 and ck["seed"] == 1
    f, g, _ = assemble("core", pop["core"], pop, "cuda")
    em = []
    for batch in np.array_split(np.arange(len(pop["core"])), 56):
        em.append(net.features(*get_batch(f, g, batch)))
    x = torch.cat(em)
    assert x.shape == (3244, 128) and x.isfinite().all()
    np.savez(DEST / "features.npz", ids=pop["core"], features=x.cpu().numpy())
    return x, report


def main():
    info = gpu()
    torch.set_num_threads(1)
    meta, pop, folds = membership()
    upstream = json.loads((SOURCE / "split.json").read_bytes())["split"]
    seen = {c for part in upstream.values() for c in part}
    assert set(pop["core"]).isdisjoint(seen)
    for key in ["group", "sha256"]:
        source = {h for c in seen for h in meta[c][key].split("|")}
        assert source.isdisjoint(h for c in pop["core"] for h in meta[c][key].split("|"))
    DEST.mkdir(exist_ok=False)
    index = {c: i for i, c in enumerate(pop["core"])}
    latent, source = embedding(pop)
    summary = {
        "device": info,
        "source_checkpoint": source["sha256"],
        "encoder_and_pure_head": source["params"],
        "features": digest(DEST / "features.npz"),
        "folds": digest(Q / "folds.json"),
        "model_type": "Frozen unified 97862 encoder, one fold-local supervised readout per task",
        "seed": 1,
        "script": digest(Path(__file__)),
        "lj_c3": digest(OUT / "lj_c3.npz"),
        "core_arrays": digest(OUT / "core_arrays.npz"),
    }
    assert summary["lj_c3"] == json.loads((OUT / "lj_c3.json").read_bytes())["sha"]
    params = source["params"]
    data = {}
    for task in [C3, CH]:
        ids, (x, n, e, p, y) = prepare(task, pop)
        assert ids == pop[task]
        for f in range(5):
            split = partition(folds[task], f)
            for key in ("group", "sha256"):
                sets = [{h for c in part for h in meta[c][key].split("|")} for part in split]
                assert len(set.union(*sets)) == sum(map(len, sets))
        xx = torch.cat([x, latent[[index[c] for c in ids]]], 1)
        data[task] = ids, (xx, n, e, p, y)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for task in [C3, CH]:
            model = run(task, "full", 1, data[task], pop, folds, DEST)
            summary[task] = sum(p.numel() for p in model.parameters())
            params += summary[task]
    stream.synchronize()
    assert params <= 8000000
    summary.update(
        total_params_including_both_readouts=params, peak_reserved=torch.cuda.max_memory_reserved()
    )
    write(DEST / "run.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
