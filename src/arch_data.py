"""Fixed nonblind membership. All outputs are private to Q3.4."""

import json
import os
import subprocess
from pathlib import Path

from q3data import C3, O, Q, permitted, sha
from q3metrics import CH, group_folds

OUT = Path(os.environ["ARCH"])
HASH = {
    "cohort.json": "7beef3c089fd81c37a1be2fed620b29de53a2db3446a2f1853a1230ab2828086",
    "folds.json": "57b474a4c67eae149fa51220c5b80dab709c5c3b7ec8dde67b4c34d763131612",
    "index.json": "f2bf84de07893ffb9fd4d62bf6e78b0067946057d57741a0cca0efef57287535",
    CH + ".csv": "736ec1061083ecfc4c9ce1d9c106eb409f41d495f766ac3becba36d50e7096c8",
    C3 + ".csv": "e684c7d1f1a040c6fd87f9fee6199e0132723438fec9f6de32dad24b5d511b3f",
}


def membership():
    for name, digest in HASH.items():
        if sha(((Q if name.endswith("json") else O) / name).read_bytes()) != digest:
            raise ValueError(name)
    pop = json.loads((Q / "cohort.json").read_bytes())
    folds = json.loads((Q / "folds.json").read_bytes())
    meta = permitted()
    assert set(pop["full"]) <= meta.keys()
    assert group_folds(meta, pop) == folds
    h = [pop[k] for k in ("independent", "val", "test")]
    assert list(map(len, h)) == [97862, 200, 200]
    group = lambda ids: {meta[c]["group"] for c in ids}
    assert group(pop["full"]).isdisjoint(group(pop["core"]))
    for sections in (h, folds[C3], folds[CH]):
        assert all(meta[c]["role"] == "dev" for ids in sections for c in ids)
        assert sum(len(group(ids)) for ids in sections) == len(group(c for ids in sections for c in ids))
    return meta, pop, folds


def gpu():
    import torch

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    row = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "1",
            "--query-gpu=index,memory.free,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    index, free, draw, limit = map(float, row.split(","))
    if index != 1 or draw >= limit * 0.9:
        raise RuntimeError(row)
    assert torch.cuda.device_count() == 1
    avail, total = torch.cuda.mem_get_info()
    cap = min(int(min(avail, free * 2**20) * 2 / 3) - 2**30, 32 * 2**30)
    if cap < 4 * 2**30:
        raise RuntimeError(row)
    torch.cuda.set_per_process_memory_fraction(cap / total)
    print("GPU", row, "cap", cap)
    return {"smi": row, "cap": cap}
