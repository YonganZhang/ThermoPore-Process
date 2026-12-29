"""Assemble joint curves by process task name, independent of training order."""

import hashlib
import math
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

from blind_evaluate import PRED, check
from blind_freeze import B, H, O, create, digest
from families import atoms
from harness import emit, read


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.environ["A"] = str(O)
    worker = Path.cwd().parent / "wt-process-audit/src"
    sys.path.insert(0, str(worker))
    from process_regret import CBM, COAL, load_predictions

    check(H / "predictions.sha256")
    targets = {"hmof": (COAL, 5), "core": (CBM, 3)}
    meta = {r["id"]: r for r in read(H / "ids.csv")}
    saved = {}
    for item in ["violations.csv", "process_support.csv"]:
        old = H / item
        saved[item] = digest(old)
    base = [r for r in read(H / "violations.csv") if r["panel"] != "joint"]
    support, ready, summary = [], [], []
    for ds, (keys, n) in targets.items():
        ids = sorted(k for k in meta if k.startswith("hMOF-") == (ds == "hmof"))
        ref = {
            (r["sample_id"], r["task"]): float(r["truth"])
            for r in read(H / "truth.csv")
            if r["dataset"] == ds and r["truth"] and r["task"] in keys
        }
        y = np.array([[ref.get((i, k), np.nan) for k in keys] for i in ids])
        known, complete = np.isfinite(y).any(1), np.isfinite(y).all(1)
        pos = (y > 0).all(1)
        all_ok = pos.copy()
        for p in sorted((PRED / ds).glob("*/pred.csv")):
            m = p.parent.name
            rows = read(p)
            data = {(r["sample_id"], r["task"]): float(r["prediction"]) for r in rows}
            if not set(keys) <= {r["task"] for r in rows}:
                continue
            v = np.array([[data[i, k] for k in keys] for i in ids])
            assert np.isfinite(v).all()
            decreasing = (np.diff(v[:, :n]) < 0).any(1) | (np.diff(v[:, n:]) < 0).any(1)
            invalid, neg = (v <= 0).any(1), (v < 0).any(1)
            for scope, mask in [
                ("all", np.ones(len(ids), bool)),
                ("labeled_ids", known),
            ]:
                bad = (invalid | decreasing)[mask]
                base.append(
                    {
                        "dataset": ds,
                        "panel": "joint",
                        "model": m,
                        "scope": scope,
                        "n": int(mask.sum()),
                        "negative": int(neg[mask].sum()),
                        "nonpositive": int(invalid[mask].sum()),
                        "decreasing": int(decreasing[mask].sum()),
                        "negative_or_decreasing": int((neg | decreasing)[mask].sum()),
                        "bad": int(bad.sum()),
                        "bad_pct": float(100 * bad.mean()),
                    }
                )
            expected = {i: 0 for i, ok in zip(ids, pos & ~invalid, strict=True) if ok}
            seed = int(rows[0]["seed"])
            got, kind = load_predictions([p], keys, expected, seed)
            for c in expected:
                assert got[c] == [data[c, k] for k in keys]
            summary.append(
                {
                    "dataset": ds,
                    "model": m,
                    "kind": kind,
                    "seed": seed,
                    "reference_complete": int(complete.sum()),
                    "reference_positive": int(pos.sum()),
                    "reader_accepted": len(got),
                }
            )
            all_ok &= ~invalid
            for j, c in enumerate(ids):
                support.append(
                    {
                        "dataset": ds,
                        "sample_id": c,
                        "family": meta[c]["group"],
                        "model": m,
                        "table_present": int(known[j]),
                        "complete_reference": int(complete[j]),
                        "all_positive": int(not invalid[j]),
                        "decreasing": int(decreasing[j]),
                        "reference_positive": int(pos[j]),
                        "reader_accepted": int(c in got),
                    }
                )
        with zipfile.ZipFile(B / "raw.zip") as z:
            for j in np.flatnonzero(known):
                c = ids[j]
                raw = z.read(c + ".cif")
                sha = hashlib.sha256(raw).hexdigest()
                assert sha in meta[c]["sha256"].split("|")
                a = atoms(raw)
                rho = float(a.get_masses().sum() / a.get_volume() * 1660.53906660)
                assert math.isfinite(rho) and rho > 0
                ready.append(
                    {
                        "dataset": ds,
                        "sample_id": c,
                        "family": meta[c]["group"],
                        "fold": 0,
                        "rho_kg_m3": rho,
                        "raw_sha256": sha,
                        "complete_reference": int(complete[j]),
                        "reference_positive": int(pos[j]),
                        "common_positive": int(all_ok[j]),
                    }
                )
        print(
            ds, int(known.sum()), int(complete.sum()), int(pos.sum()), int(all_ok.sum())
        )
    assert len(ready) == 29 and len(summary) == 13
    create(
        H / "process_check.json",
        {
            "change": "Original positional hMOF joint slice included two CH4 channels. Replace only joint and process bookkeeping with named CO2/N2 and CH4/N2 channels. Single-gas metrics, labels and original predictions unchanged.",
            "superseded_bookkeeping_sha256": saved,
            "reader_sha256": digest(worker / "process_regret.py"),
            "keys": {k: v[0] for k, v in targets.items()},
            "scope": "Only positive complete reference and positive raw predictions enter load_predictions. All raw values remain in the accuracy and physics tables. No process model run.",
        },
    )
    emit(H / "violations.csv", base)
    emit(H / "process_support.csv", support)
    emit(H / "process_ready.csv", ready)
    emit(H / "process_reader.csv", summary)


if __name__ == "__main__":
    main()
