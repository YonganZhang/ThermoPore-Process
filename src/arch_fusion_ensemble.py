"""Score three seed-specific readout pairs sharing one frozen hMOF encoder."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from arch_core_compare import REPS, RNG, check_values, compare, physical, references
from arch_data import OUT, membership
from arch_eval import KEYS, SEEDS, TASKS, ensemble, score
from arch_fusion_core import DEST
from arch_fusion_score import BASES, NAME, REVIEW, replay
from arch_fusion_seeds import EXTRA
from arch_process_export import digest, manifest, verified
from arch_stats import draws
from arch_unified_cache import ROOT
from harness import emit, read
from q3data import C3, write
from q3metrics import CH, columns

TARGET = ROOT / "core_ensemble_review"
COMPARATORS = (*BASES, NAME)
CANDIDATE = "unified_ensemble"


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(2)
    meta, pop, folds = membership()
    run = json.loads((DEST / "run.json").read_bytes())
    extra = json.loads((EXTRA / "run.json").read_bytes())
    assert extra["encoder_seed"] == run["seed"] == 1 and extra["readout_seeds"] == list(SEEDS)
    assert extra["device"]["smi"].startswith("1,") and extra["peak_reserved"] <= extra["device"]["cap"]
    assert (
        extra["params_shared_encoder_plus_three_readout_pairs"]
        == run["encoder_and_pure_head"] + len(SEEDS) * (run[C3] + run[CH])
        <= 8000000
    )
    sources = {
        DEST / "run.json": extra["base"],
        EXTRA / "run.json": digest(EXTRA / "run.json"),
        Path(__file__).with_name("arch_fusion_seeds.py"): extra["script"],
        Path(__file__): digest(Path(__file__)),
    }
    for folder, name in ((REVIEW, "SHA256SUMS"), (REVIEW, "inputs.sha256")):
        sources[folder / name] = digest(folder / name)
        for line in (folder / name).read_text().splitlines():
            h, n = line.split("  ", 1)
            sources[folder / n] = h
    assert all(digest(p) == h for p, h in sources.items())
    with np.load(DEST / "features.npz") as d:
        assert list(d["ids"]) == pop["core"] and digest(DEST / "features.npz") == run["features"]
        latent = dict(zip(d["ids"], d["features"], strict=True))
    tables = {key: [] for key in ("core_12", "paired_48", "aligned", "folds", "replay", "members")}
    for task in (C3, CH):
        ids, y, phys, origin = verified(task, pop, folds)
        sources.update({OUT / p: h for p, h in origin.items()})
        by_id = {c: f for f, part in enumerate(folds[task]) for c in part}
        fold = np.array([by_id[c] for c in ids])
        family = np.array([meta[c]["group"] for c in ids])
        predictions = []
        for seed in SEEDS:
            folder = DEST if seed == 1 else EXTRA / str(seed)
            z, checks = replay(
                task, ids, y, meta, pop, folds, latent, run, sources, directory=folder, seed=seed
            )
            predictions.append(z)
            tables["replay"].extend([dict(seed=seed, **r) for r in checks])
            for gas, cols in TASKS[task].items():
                tables["members"].append(
                    dict(gas=gas, seed=seed, **dict(zip(KEYS, score(y[:, cols], z[:, cols]), strict=True)))
                )
        avg = ensemble(task, predictions, "full")
        assert np.isfinite(avg).all() and (avg > 0).all()
        if task == C3:
            np.testing.assert_allclose(avg[:, 0], avg[:, 1] / avg[:, 2], rtol=1e-12, atol=0)
            tables["henry"] = [
                {
                    "sample_id": c,
                    "fold": fold[i],
                    "selectivity": avg[i, 0],
                    "k_c3h6": avg[i, 1],
                    "k_c3h8": avg[i, 2],
                }
                for i, c in enumerate(ids)
            ]
        else:
            assert (np.diff(avg.reshape(len(ids), 2, 3), axis=2) >= 0).all()
        names = columns(task)
        y = y[:, : len(names)]
        models = references(task, ids, y, fold, sources)
        models.update({k: v[:, : len(names)] for k, v in phys.items()})
        models[NAME] = predictions[0][:, : len(names)]
        models[CANDIDATE] = avg[:, : len(names)]
        if task == CH:
            tables["violations"], tables["curve_details"] = physical(models, ids, family, fold)
            assert all(r["any_bad_ids"] == 0 for r in tables["violations"] if r["model"] == CANDIDATE)
        for i, j in zip(*np.where(np.isfinite(y)), strict=True):
            tables["aligned"].append(
                dict(
                    task=task,
                    sample_id=ids[i],
                    family=family[i],
                    fold=fold[i],
                    target=names[j],
                    truth=y[i, j],
                    **{k: v[i, j] for k, v in models.items()},
                )
            )
        weight, _ = draws(family, fold, REPS, seed=RNG)
        for gas, cols in TASKS[task].items():
            compare(
                task,
                gas,
                y[:, cols],
                {k: v[:, cols] for k, v in models.items()},
                weight,
                fold,
                family,
                tables,
                bases=COMPARATORS,
                candidates=(CANDIDATE,),
            )
    check_values(tables["core_12"], sources)
    for r, old in zip(tables["core_12"], read(REVIEW / "core_12.csv"), strict=True):
        assert (r["gas"], r["metric"]) == (old["gas"], old["metric"]) and r[NAME] == float(old[NAME])
    tables["paired"] = tables.pop("paired_48")
    assert len(tables["paired"]) == 72 and len(tables["aligned"]) == 19298 and len(tables["replay"]) == 30
    summary = {}
    for ref in COMPARATORS:
        rows = [r for r in tables["paired"] if r["baseline"] == ref]
        summary[ref] = {
            "wins": sum(int(r["gain"] > 0) for r in rows),
            "lower_positive": sum(int(r["ci_low"] > 0) for r in rows),
            "mae_reduction_pct": {
                r["gas"]: 100 * r["gain"] / r["reference_score"] for r in rows if r["metric"] == "mae"
            },
            "exact_p": sorted({r["p_two_sided"] for r in rows}),
        }
    TARGET.mkdir(exist_ok=True)
    for name, rows in tables.items():
        emit(TARGET / (name + ".csv"), rows)
    (TARGET / "inputs.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(sources.items())))
    write(
        TARGET / "summary.json",
        {
            "comparisons": summary,
            "run": extra,
            "scope": "Supplement. The hMOF seed-1 encoder is frozen. CoRE readouts use seeds 1, 7 and 19. Use the ratio of geometric-mean Henry coefficients for C3. Average raw loadings for CH4 and N2. hMOF predictions remain single-seed. Conditional family intervals and signed ranks are computed after ensembling. The 3 initializations do not add folds.",
            "metrics": json.loads((REVIEW / "summary.json").read_bytes())["metrics"],
        },
    )
    manifest(TARGET)
    print(summary)


if __name__ == "__main__":
    main()
