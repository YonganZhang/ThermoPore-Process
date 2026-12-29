"""Run only reference models that the interrupted one-shot call never entered."""

from pathlib import Path

import numpy as np
import torch

import blind_predict as bp
from arch_data import gpu
from arch_eval import SEEDS
from blind_freeze import LOCK, A, B, D, H, create, digest, jsonfile, now, sums, verify
from q3metrics import C3, CH


def intact():
    for line in (H / "partial.sha256").read_text().splitlines():
        h, n = line.split("  ", 1)
        assert digest(Path(n)) == h
    assert not (H / "opened.json").exists() and not bp.SEAL.exists()
    for name, h in jsonfile(H / "protocol.json")["source"].items():
        assert digest(Path(name)) == h


@torch.no_grad()
def main():
    intact()
    verify(LOCK)
    assert not any(bp.DIR.glob("*/*spb*")) and not any(bp.DIR.glob("*/*lightgbm*"))
    assert len(list(bp.DIR.glob("*/*/pred.csv"))) == 13
    info = gpu()
    torch.set_num_threads(2)
    bp.used = {D / "tensors.pt": verify(D / "tensors.pt")}
    checks = {}

    def done(name, path, n):
        bp.used[path / "best.pt"] = verify(path / "best.pt")
        checks[name] = {
            "profiles": n,
            "bad": 0,
            "evidence": "saved prediction is downstream of the strict raising check in blind_predict.py",
        }

    for size in (4996, 97862):
        done(f"unified_{size}", A / "unified" / f"unified_{size}", 24)
    done("phys_4996", A / "coal_4996/phys_4996", 48)
    for seed in SEEDS:
        root = A / "transfer/full" / str(seed)
        bp.used[root / "full/0/best.pt"] = verify(root / "full/0/best.pt")
        for name, n in [("independent", 48), ("mix", 24)]:
            done(f"phys_{name}_{seed}", root / name / "0", n)
        for f in range(5):
            uni = A / "unified" / ("core" if seed == 1 else f"core_extra/{seed}")
            for task in (CH, C3):
                done(f"{task}_unified_{seed}_{f}", uni / task / str(f), 530)
            done(f"{CH}_phys_{seed}_{f}", root / CH / str(f), 530)
    assert len(checks) == 54
    assert "('violations', 2, 'c3h6c3h8coremof'" in (H / "initial_run.log").read_text()
    checks["phys_c3_incomplete"] = {
        "profiles_in_failing_batch": 530,
        "bad_in_failing_batch": 2,
        "complete": False,
        "note": "No C3 labels. Bad is the union of checks, two gas profiles may correspond to one ID. The exception did not preserve sample identity or subtype. No rerun.",
    }
    with np.load(B / "blind_features.npz") as a:
        ids = list(a["ids"])
        x = a["x"]
    bp.cache = bp.Grids(ids)
    for task in ("independent", CH, C3):
        bp.reference(
            task, ids[:12] if task == "independent" else ids[12:], x[:12] if task == "independent" else x[12:]
        )
    intact()
    create(H / "head_tests.json", checks)
    create(
        H / "inference.json",
        {
            "time": now(),
            "device": info,
            "peak_reference": torch.cuda.max_memory_reserved(),
            "reference_only_continuation": digest(Path(__file__)),
            "code": digest(Path(bp.__file__)),
            "models": {str(k): v for k, v in sorted(bp.used.items())},
            "primary": "See protocol.json. External fold 0, supplemental ensemble seed -1. No output repair. Interrupted supplemental Phys C3 head left unscored. All published predictions generated once.",
        },
    )
    files = [p for p in bp.DIR.rglob("*") if p.is_file()] + [p for p in H.iterdir() if p.is_file()]
    sums(bp.SEAL, files)
    print("SEALED", digest(bp.SEAL), len(bp.used))


if __name__ == "__main__":
    main()
