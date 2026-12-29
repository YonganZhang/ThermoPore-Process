"""Second implementation using CPU checkpoint replay and literal family replication from the CSVs."""

import argparse
import json
import os

import numpy as np
import torch
from check_arch_core_pair import KEYS, SIGN, repeated, verify

from arch_coal import COLUMNS, NAMES
from arch_coal_export import GROUPS
from arch_data import OUT, membership
from arch_fusion_eval import EXPORT, SIZES
from arch_fusion_score import BASES, NAME, REVIEW
from arch_process_export import digest
from arch_unified import Unified
from arch_unified_data import ROOT, assemble, get_batch
from harness import read, restore
from q3data import write


def verify_manifest(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        h, filename = line.split("  ", 1)
        assert digest(folder / filename) == h
    return digest(folder / "SHA256SUMS")


@torch.no_grad()
def replay(sizes, base):
    _, pop, _ = membership()
    ids = pop["val"] + pop["test"]
    fields, graph, _ = assemble("full", ids, pop, "cpu")
    result = {}
    with np.load(OUT / "full_arrays.npz") as data:
        lookup = {c: i for i, c in enumerate(data["ids"])}
        x, n, y = (torch.from_numpy(data[k]) for k in ("x", "n", "y"))
    for size in sizes:
        name = f"unified_{size}"
        folder = ROOT / name
        tr = json.loads((folder / "split.json").read_bytes())["split"]["independent"]
        ix = [lookup[c] for c in tr]
        assert len(ix) == size and set(tr).isdisjoint(ids)
        info = json.loads((folder / "fit.json").read_bytes())
        assert info["sha256"] == digest(folder / "best.pt")
        ck = restore(folder)
        assert (ck["size"], ck["seed"], ck["epoch"], ck["val"]) == (size, 1, info["epoch"], info["best_val"])
        net = Unified(x.shape[1]).eval()
        train = y[ix][:, COLUMNS]
        padded = torch.zeros(size, 28)
        padded[:, COLUMNS] = train
        np.testing.assert_allclose(
            ck["sd"].numpy(), np.nanstd(train.numpy(), axis=0, dtype=float), rtol=1e-6, atol=1e-7
        )
        net.calibrate(x[ix], n[ix], padded)
        for key in ("mu", "sd", "node_mu", "node_sd", "target_mean", "target_std"):
            torch.testing.assert_close(ck["state"][key], getattr(net, key), rtol=2e-5, atol=2e-5)
        net.load_state_dict(ck["state"], strict=True)
        z = torch.cat(
            [net(*get_batch(fields, graph, b)) for b in np.array_split(np.arange(len(ids)), 11)]
        ).numpy()
        with np.load(folder / "pred.npz") as d:
            raw = np.vstack([d["validation"], d["pred"]])
        assert (z > 0).all() and np.isfinite(z).all()
        # Stored predictions were evaluated with high matmul precision on GPU (TF32 allowed).
        np.testing.assert_allclose(z, raw, rtol=0.003, atol=1e-7)
        if base == EXPORT:
            rows = read(base / name / "pred.csv")
            keyed = {(r["sample_id"], r["task"]): float(r["prediction"]) for r in rows}
            assert len(keyed) == len(rows) == 2800
            np.testing.assert_array_equal([[keyed[c, k] for k in NAMES] for c in pop["test"]], raw[200:])
        result[name] = {
            "n_development": len(ids),
            "max_relative_drift": float(abs(z / raw - 1).max()),
            "max_q_drift": float(abs(z[:, :7] - raw[:, :7]).max()),
            "max_Qst_drift": float(abs(z[:, 7:] - raw[:, 7:]).max()),
        }
        print(name, result[name])
    return result


def paired(base, sizes):
    rows = read(base / "aligned.csv")
    pairs = read(base / "paired.csv")
    assert len({(r["sample_id"], r["task"]) for r in rows}) == len(rows) == 2800
    worst = 0
    count = 0
    for group, s in GROUPS.items():
        sub = [dict(r, fold="0", target=r["task"]) for r in rows if r["task"] in NAMES[s]]
        metrics = [r for r in pairs if r["panel"] == group]
        models = sorted({r[k] for r in metrics for k in ("model", "reference")})
        scores = repeated(sub, models)
        for r in metrics:
            k = KEYS.index(r["metric"])
            a, b = (scores[:, models.index(r[m]), k] for m in ("reference", "model"))
            diff = (a - b) * SIGN[k]
            bounds = np.percentile(diff[2:], [2.5, 97.5])
            expected = np.array(
                [float(r[key]) for key in ("reference_score", "score", "gain", "low", "high")]
            )
            actual = np.array([a[0], b[0], diff[0], *bounds])
            np.testing.assert_allclose(expected, actual, rtol=1e-9, atol=1e-10)
            worst = max(worst, float(abs(expected - actual).max()))
            count += 1
    assert count == len(pairs) == 40 * len(sizes)
    if base == EXPORT:
        sensitivity = read(base / "family_sensitivity.csv")
        assert len(sensitivity) == 12 * len(GROUPS) * len(sizes)
        for r in sensitivity:
            panel_rows = [u for u in rows if u["task"] in NAMES[GROUPS[r["panel"]]] and u["truth"]]
            for key, same in (("mae_gain_family", True), ("mae_gain_others", False)):
                data = [u for u in panel_rows if (u["family"] == r["family"]) == same]
                if not data:
                    assert r[key] == "" and r["labeled_ids"] == "0"
                    continue
                gains = [
                    abs(float(u["spb_multi"]) - float(u["truth"]))
                    - abs(float(u[r["model"]]) - float(u["truth"]))
                    for u in data
                ]
                np.testing.assert_allclose(float(r[key]), np.mean(gains), rtol=1e-10, atol=1e-12)
    return {"pairs": count, "limits": 2 * count, "max_difference": worst}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("matched", "4b", "core", "ensemble"))
    panel = p.parse_args().panel
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(3)
    if panel == "ensemble":
        from arch_fusion_ensemble import CANDIDATE, COMPARATORS, TARGET

        h = verify_manifest(TARGET)
        verify(TARGET, (*COMPARATORS, CANDIDATE), "paired.csv", 72)
        report = {"manifest": h, "intervals": 72, "exact_tests": 72}
    elif panel == "core":
        h = verify_manifest(REVIEW)
        verify(REVIEW, (*BASES, NAME), "paired.csv", 60)
        report = {"manifest": h, "intervals": 60, "exact_tests": 60}
    else:
        sizes = SIZES if panel == "4b" else SIZES[:1]
        base = EXPORT if panel == "4b" else ROOT / "matched_review"
        report = {
            "manifest": verify_manifest(base),
            "checkpoints": replay(sizes, base),
            "stats": paired(base, sizes),
        }
    write(ROOT / (panel + "_verified.json"), report)
    print(report)
