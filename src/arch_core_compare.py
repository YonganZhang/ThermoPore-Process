"""CPU-only paired CoRE evaluation against the original seed-1 submissions."""

import itertools
import os

import numpy as np
from scipy.stats import rankdata

from arch_data import HASH, OUT, membership
from arch_eval import KEYS, SEEDS, TASKS, score
from arch_process_export import DEST, PHYS, digest, manifest, verified
from arch_stats import draws, resample
from harness import emit, read
from q3data import C3, O, Q, write
from q3metrics import CH, columns

DESTINATION = OUT / "core_paired_seed1"
REFERENCES = {"lightgbm": "lightgbm", "spb_multi": "spb_multi", "geo": "pore"}
BASES = ("spb_multi", "geo")
SIGN = np.array([1, -1, 1, 1])
REPS = 2000
RNG = 4417


def signed_rank(delta):
    """Exact conditional sign enumeration, discarding zeros and using midranks."""
    delta = np.asarray(delta)
    assert delta.ndim == 1 and np.isfinite(delta).all() and len(delta) <= 5
    delta = delta[delta != 0]
    ranks = rankdata(abs(delta))
    positive = ranks[delta > 0].sum()
    w = min(positive, ranks.sum() - positive)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(delta))))
    p = np.mean(abs(signs @ ranks) >= abs(np.sign(delta) @ ranks))
    return {
        "n_nonzero": len(delta),
        "fold_wins": int((delta > 0).sum()),
        "W": float(w),
        "p_two_sided": float(p),
    }


def references(task, ids, y, fold, sources):
    index = {c: i for i, c in enumerate(ids)}
    names = columns(task)
    expected = set(zip(*np.where(np.isfinite(y)), strict=True))
    result = {}
    for name, kind in REFERENCES.items():
        left = expected.copy()
        z = np.full_like(y, np.nan)
        for f in range(5):
            path = Q / "runs" / task / str(f) / kind / "pred.csv"
            sources[path] = digest(path)
            for r in read(path):
                i, j = index[r["sample_id"]], names.index(r["task"])
                left.remove((i, j))  # fail on duplicates, unknown keys and missing-label rows
                assert fold[i] == int(r["fold"]) == f and r["kind"] == kind and int(r["seed"]) == 1
                assert abs(float(r["truth"]) - y[i, j]) <= 1e-8 * max(1.0, abs(y[i, j]))
                z[i, j] = float(r["prediction"])
        assert not left and np.array_equal(np.isfinite(z), np.isfinite(y))
        result[name] = z
    return result


def curve_flags(z, tolerance=0):
    """Shape is (ID, gas, pressure). Missing entries never confirm a pass."""
    finite = np.isfinite(z)
    neg = finite & (z < -tolerance)
    # Check all available ordered pairs, including endpoints if the middle is absent.
    a, b = np.triu_indices(z.shape[-1], 1)
    dec = finite[..., a] & finite[..., b] & ((z[..., b] - z[..., a]) < -tolerance)
    return finite, neg, dec


def physical(models, ids, family, fold):
    rows, details = [], []
    curves = {m: z.reshape(len(ids), 2, 3) for m, z in models.items()}
    common = np.logical_and.reduce([np.isfinite(z).all(2) for z in curves.values()])
    for name, z in curves.items():
        for tol in (0.0, 1e-6):
            valid, neg, dec = curve_flags(z, tol)
            if tol == 0:
                for i, j in zip(*np.where(neg.any(2) | dec.any(2) | ~valid.all(2)), strict=True):
                    details.append(
                        dict(
                            model=name,
                            sample_id=ids[i],
                            family=family[i],
                            fold=fold[i],
                            gas=("CH4", "N2")[j],
                            complete=int(valid[i, j].all()),
                            negative=int(neg[i, j].any()),
                            decreasing=int(dec[i, j].any()),
                            **{
                                p: x if np.isfinite(x) else None
                                for p, x in zip(("q_0.1", "q_1", "q_10"), z[i, j], strict=True)
                            },
                        )
                    )
            for gas, js in [("CH4", [0]), ("N2", [1]), ("either", [0, 1])]:
                present = valid[:, js]
                for subset, use in [
                    ("common_complete", common[:, js].all(1)),
                    ("available_only", present.any((1, 2))),
                ]:
                    v = present[use]
                    n, d = neg[use][:, js], dec[use][:, js]
                    neg_id, dec_id = n.any((1, 2)), d.any((1, 2))
                    bad = neg_id | dec_id
                    rows.append(
                        {
                            "model": name,
                            "gas": gas,
                            "subset": subset,
                            "tolerance": tol,
                            "n_ids": len(v),
                            "incomplete_ids": int((~v.all((1, 2))).sum()),
                            "n_points": int(v.sum()),
                            "negative_points": int(n.sum()),
                            "negative_ids": int(neg_id.sum()),
                            "decreasing_ids": int(dec_id.sum()),
                            "any_bad_ids": int(bad.sum()),
                            "any_bad_percent": float(100 * bad.mean()),
                        }
                    )
    return rows, details


def compare(task, gas, target, models, w, fold, family, panels, *, bases=BASES, candidates=PHYS):
    point, replicate, folds = {}, {}, {}
    for name, z in models.items():
        point[name] = score(target, z)
        folds[name] = np.stack([score(target[fold == f], z[fold == f]) for f in range(5)])
        for f, s in enumerate(folds[name]):
            panels["folds"].append(
                dict(
                    task=task,
                    gas=gas,
                    model=name,
                    fold=f,
                    n_ids=int((fold == f).sum()),
                    **dict(zip(KEYS, s, strict=True)),
                )
            )
        if name in (*bases, *candidates):
            replicate[name] = resample(target, z, w)
            assert np.isfinite(replicate[name]).all()
    for j, key in enumerate(KEYS):
        panels["core_12"].append(
            dict(
                task=task,
                gas=gas,
                metric=key,
                n_ids=len(fold),
                families=len(set(family)),
                n_points=int(np.isfinite(target).sum()),
                **{m: s[j] for m, s in point.items()},
            )
        )
    for ref, candidate in itertools.product(bases, candidates):
        gain = (point[ref] - point[candidate]) * SIGN
        low, high = np.quantile((replicate[ref] - replicate[candidate]) * SIGN, [0.025, 0.975], axis=0)
        by_fold = (folds[ref] - folds[candidate]) * SIGN
        for j, key in enumerate(KEYS):
            panels["paired_48"].append(
                dict(
                    task=task,
                    gas=gas,
                    metric=key,
                    baseline=ref,
                    candidate=candidate,
                    reference_score=point[ref][j],
                    candidate_score=point[candidate][j],
                    gain=gain[j],
                    ci_low=low[j],
                    ci_high=high[j],
                    reps=len(w),
                    **signed_rank(by_fold[:, j]),
                )
            )
        print(gas, candidate, "vs", ref, "95% lower", low)


def check_values(rows, sources):
    path = Q / "core_vs_spb_multi.csv"
    macro = OUT / "with_spb7/macro.csv"
    sources.update({p: digest(p) for p in (path, macro)})
    old = {("C3" if r["gas"] == "S" else r["gas"], r["metric"]): r for r in read(path)}
    previous = {(r["task"], r["gas"], r["model"]): r for r in read(macro)}
    assert len(rows) == len(old) == 12
    for r in rows:
        k = r["metric"]
        ref = old[r["gas"], k]
        assert ref["comparator"] == "spb_multi"
        expected = [ref["baseline"], ref["pore"]] + [
            previous[r["task"], r["gas"], m][k] for m in ("lightgbm", "full_1", "full")
        ]
        np.testing.assert_allclose(
            [r[m] for m in (*BASES, "lightgbm", *PHYS)], np.array(expected, float), rtol=1e-10, atol=1e-12
        )


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    meta, pop, folds = membership()
    sources = {(Q if n.endswith(".json") else O) / n: h for n, h in HASH.items()}
    panels = {k: [] for k in ("core_12", "paired_48", "folds", "per_target", "aligned")}
    for task in (C3, CH):
        ids, y, phys, origin = verified(task, pop, folds)
        sources.update({OUT / k: h for k, h in origin.items()})
        membership_by_id = {c: f for f, part in enumerate(folds[task]) for c in part}
        fold = np.array([membership_by_id[c] for c in ids])
        family = np.array([meta[c]["group"] for c in ids])
        names = columns(task)
        y = y[:, : len(names)]
        models = references(task, ids, y, fold, sources)
        models.update({m: z[:, : len(names)] for m, z in phys.items()})
        assert np.isfinite(y).any(1).all()
        if task == CH:
            for m in PHYS:
                p = DEST / f"core_ch4n2_{m}.csv"
                sources[p] = digest(p)
                saved = read(p)
                assert [(r["sample_id"], r["family"], int(r["fold"])) for r in saved] == list(
                    zip(ids, family, fold, strict=True)
                )
                np.testing.assert_array_equal([[float(r[n]) for n in names] for r in saved], models[m])
            panels["violations"], panels["curve_details"] = physical(models, ids, family, fold)
        for i, j in zip(*np.where(np.isfinite(y)), strict=True):
            panels["aligned"].append(
                dict(
                    task=task,
                    sample_id=ids[i],
                    family=family[i],
                    fold=fold[i],
                    target=names[j],
                    truth=y[i, j],
                    **{m: z[i, j] for m, z in models.items()},
                )
            )
        w, _ = draws(family, fold, REPS, seed=RNG)
        for gas, js in TASKS[task].items():
            for j in js:
                for m, z in models.items():
                    panels["per_target"].append(
                        dict(
                            task=task,
                            gas=gas,
                            target=names[j],
                            model=m,
                            n=int(np.isfinite(y[:, j]).sum()),
                            **dict(zip(KEYS, score(y[:, [j]], z[:, [j]]), strict=True)),
                        )
                    )
            compare(task, gas, y[:, js], {m: z[:, js] for m, z in models.items()}, w, fold, family, panels)
    check_values(panels["core_12"], sources)
    assert len(panels["paired_48"]) == 48 and len(panels["aligned"]) == 19298
    summary = {}
    for ref, candidate in itertools.product(BASES, PHYS):
        results = [r for r in panels["paired_48"] if (r["baseline"], r["candidate"]) == (ref, candidate)]
        summary[f"{candidate}_vs_{ref}"] = {
            "wins": sum(int(r["gain"] > 0) for r in results),
            "positive_lower": sum(int(r["ci_low"] > 0) for r in results),
            "p_values": sorted({r["p_two_sided"] for r in results}),
        }
    print(summary)
    assert all(digest(p) == h for p, h in sources.items())
    folder = OUT / ".core_pair_stage"
    folder.mkdir(exist_ok=True)
    for name, rows in panels.items():
        emit(folder / f"{name}.csv", rows)
    (folder / "inputs.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(sources.items())))
    write(
        folder / "summary.json",
        {
            "summary": summary,
            "inputs": "Development OOF only. Same fold, sample ID, target and truth mask in all five models. Original LightGBM is shown for context.",
            "candidates": {"phys_seed1": [1], "phys_ensemble": list(SEEDS)},
            "recipe": "transfer/full",
            "references": {
                "geo": "pore seed 1",
                "spb_multi": "SpbNet multi-task seed 1",
                "lightgbm": "original seed 1",
            },
            "aggregation": "C3 ensemble uses the ratio of geometric mean Henry coefficients. Other ensembles average raw predictions. Pool OOF by target. Equal weight for the three pressure-specific scores within each gas. Top5 SSE sums the five largest squared errors. P95 RMSE includes errors equal to the 95th absolute-error percentile.",
            "gain": "Positive favors Phys. Reference minus candidate for errors, candidate minus reference for R2.",
            "sampling": {
                "reps": REPS,
                "seed": RNG,
                "method": "Sample whole families with replacement within each evaluation fold. Identical draws per task across pressures, gases and models. Marginal percentile 95% CIs conditional on fitted predictions. No multiplicity adjustment.",
            },
            "wilcoxon": "Exact two-sided signed-rank on five paired fold metric differences. Zero differences discarded, ties assigned midranks. Ensembles scored before differencing. Smallest possible p with five nonzero differences is 0.0625.",
            "physical": "Strict and 1e-6 absolute tolerance. Counts are distinct IDs. Common complete requires all three pressure points for the gas, or six for either. Available-only checks use every reported point and ordered pressure pair. Incomplete curves give lower bounds. Curve details list all strict violations and incomplete curves. No clipping.",
        },
    )
    manifest(folder)
    if DESTINATION.exists():
        assert {p.name: digest(p) for p in folder.iterdir()} == {
            p.name: digest(p) for p in DESTINATION.iterdir()
        }
        for p in folder.iterdir():
            p.unlink()
        folder.rmdir()
    else:
        folder.rename(DESTINATION)
    print(DESTINATION, digest(DESTINATION / "SHA256SUMS"))


if __name__ == "__main__":
    main()
