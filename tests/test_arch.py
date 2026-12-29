import numpy as np
import torch

from arch_mix import henry
from arch_net import C3, CH, MODES, PoreCavNet, R, binary, pure
from arch_prepare import compact


def test_domains():
    import json
    from pathlib import Path
    from q3data import Q
    p = json.loads((Q / 'cohort.json').read_bytes())
    assert len(p[C3]) == 1083 and len(p[CH]) == 3039
    assert len(p["full"]) == 134097
    h = json.loads((Path(__file__).resolve().parents[1] / 'data_summary/henry_check.json').read_bytes())
    assert h["max_relative"] < .0055
    assert h["paired"] == 1248 and h["above_0055"] == 0


def test_heat():
    torch.manual_seed(2)
    a, b, h = (torch.rand(3, 4, 6, dtype=torch.double) + 0.05 for _ in range(3))
    h *= 150
    p = torch.tensor([0.0, 0.05, 2.0, 100.0], dtype=torch.double)
    q, H = pure(a, b, h, p)
    assert H.max() > 66 and (q.diff() >= 0).all()
    eps = 1.0e-9
    dt = (pure(a, b, h, p, eps)[0] - pure(a, b, h, p, -eps)[0]) / (2 * eps)
    dp = (pure(a, b, h, p * np.exp(1.0e-5))[0] - pure(a, b, h, p * np.exp(-1.0e-5))[0]) / (2.0e-5)
    torch.testing.assert_close((R * dt / dp)[:, :, 1:], H[:, :, 1:], rtol=1e-6, atol=1.0e-6)


def test_mixture():
    a = torch.tensor([[1.0, 2.0]])
    b = torch.tensor([[[2.0, 0.1], [0.1, 0.8]]])
    p = torch.tensor([0.0, 0.01, 1.0, 5.0, 10.0])
    y = torch.tensor([[[0.2], [0.8]]])
    q = binary(a, b, p, y)
    den = 1 + p[:, None] * (0.2 * b[0, 0] + 0.8 * b[0, 1])
    true = (a * p[:, None] * 0.2 * b[0, 0] / den).sum(-1)
    torch.testing.assert_close(q[0, 0], true)
    assert (q[:, :, 0] == 0).all() and (q.diff() >= 0).all() and (q.sum(1) < a.sum()).all()


def test_rotation(graphs_cpu):
    x = list(graphs_cpu[0])
    a = compact(x)
    Q = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))[0]
    Q[:, 0] *= -1
    for j in (2, 4):
        x[j] = x[j] @ Q
    for before, after in zip(a, compact(x)):
        np.testing.assert_allclose(before, after, rtol=1.0e-5, atol=1.0e-5)


def test_ablation():
    for task, w in [(C3, 3), (CH, 6), ("mix", 6), ("independent", 28)]:
        for mode in MODES:
            net = PoreCavNet(task, mode, 9).eval()
            x, n, e, p = (
                torch.randn(8, 9),
                torch.randn(8, 12, 23),
                torch.eye(12).repeat(8, 1, 1),
                torch.randn(8, 2),
            )
            y = torch.randn(8, w)
            y[0, -1] = float("nan")
            net.calibrate(x, n, y)
            pred = net(x, n, e, p)
            assert pred.shape == y.shape
            if mode == "no_dir":
                n[:, :, 11:13] += 3
                torch.testing.assert_close(pred, net(x, n, e, p))
            if mode == "no_graph":
                torch.testing.assert_close(pred, net(x, -n, e, p))
            if task == C3 and mode != "direct":
                torch.testing.assert_close(pred[:, 0], pred[:, 1] - pred[:, 2])
            loss = net.loss(pred, y)
            if task == "independent" and mode == "no_heat":
                y[:, 14:] += 300
                torch.testing.assert_close(loss, net.loss(pred, y))
            loss.backward()
            assert all(t.grad is None or t.grad.isfinite().all() for t in net.parameters())


def test_two_pressure_fixture():
    from arch_pressure import mixture_pressure

    p = np.array([1.0, 5.0, 10.0])
    r = np.random.default_rng(0)
    b = r.lognormal(size=(60, 1, 1))
    a = r.lognormal(size=(60, 2, 1))
    y = a * p / (1 + b * p)
    result = mixture_pressure(y)
    assert result["total_5bar"]["mae"] < 1.0e-10
    y[:, 0, 1] += 1.0
    assert abs(mixture_pressure(y)["component_5bar"]["Xe"]["mae"] - 1.0) < 1.0e-9


def test_weighted_with_ties():
    from arch_eval import score
    from arch_stats import weighted

    rng = np.random.default_rng(12)
    y = rng.random(31)
    z = y + rng.integers(0, 5, len(y))
    w = rng.integers(0, 4, (20, len(y)))
    actual = weighted(y, z, w)
    for row, g in zip(actual, w):
        idx = np.repeat(np.arange(len(y)), g)
        np.testing.assert_allclose(row, score(y[idx, None], z[idx, None]), atol=1.0e-8)


def test_anchored_limits():
    from arch_affinity import AffinityNet, anchor

    x = torch.randn(8, 171)
    x[:, 6] = 0.5
    x[:, 168] = 0.6
    n = torch.randn(8, 12, 23)
    e = torch.eye(12).repeat(8, 1, 1)
    net = AffinityNet("independent", "full", 171).eval()
    out, (a, b, h) = net(x, n, e, anchor(x), True)
    assert out.isfinite().all() and (a > 0).all() and (b > 0).all() and (h > 0).all()


def test_reference_uses_matching_seed(tmp_path, monkeypatch):
    import json

    import arch_stats

    ids = np.arange(50)
    y = (ids + 1.0)[:, None]
    seeds = np.stack([y + 7, y + 1, y + 4])
    np.savez(
        tmp_path / "fixture_joined.npz",
        ids=ids,
        family=ids // 2,
        fold=ids // 10,
        y=y,
        pred=seeds.mean(0),
        seeds=seeds,
        spb_multi_7=y + 2,
        lightgbm=y + 2,
    )
    monkeypatch.setattr(arch_stats, "TASKS", {"fixture": {"C3": [0]}})
    arch_stats.main(tmp_path, reps=100)
    rows = json.loads((tmp_path / "uncertainty.json").read_bytes())
    gains = {r["baseline"]: r for r in rows if r["metric"] == "mae"}
    ref = gains["spb_multi_7"]
    assert (ref["candidate"], ref["seed_count"], ref["gain"]) == ("full_7", 1, 1)
    tree = gains["lightgbm"]
    assert (tree["candidate"], tree["seed_count"], tree["gain"]) == ("full", 3, -2)


def test_join_checks_ids_and_truth(tmp_path):
    import pytest

    from arch_eval import paired

    path = tmp_path / "pred.npz"
    y = np.arange(3.0)[:, None]
    np.savez(path, ids=["a", "b", "c"], pred=y + 1, y=y)
    np.testing.assert_equal(paired(path, ["c", "b", "a"], y[::-1]), y[::-1] + 1)
    with pytest.raises(AssertionError):
        paired(path, ["a", "a", "c"], y)
    with pytest.raises(AssertionError):
        paired(path, ["a", "c", "b"], y)


def test_panel_only_co2():
    from arch_panel import COL
    from arch_panel import loss as panel_loss

    class Scale:
        target_std = torch.ones(28)

    z = torch.rand(9, 28, requires_grad=True)
    y = torch.rand(9, 28)
    v = panel_loss(Scale(), z, y)
    other = sorted(set(range(28)) - set(COL))
    y[:, other] += 20
    torch.testing.assert_close(v, panel_loss(Scale(), z, y))
    v.backward()
    assert (z.grad[:, other] == 0).all() and (z.grad[:, COL] != 0).all()


def test_matched_seed_and_fold_counts():
    from arch_multiseed import compute
    from arch_stats import draws

    fold = np.arange(50) // 10
    w, group = draws(np.arange(50) // 2, fold, 100)
    y = np.arange(50.0)[:, None]
    c = np.stack([y + 2, y + 3, y + 4])
    b = np.stack([y + 1, y + 5, y + 9])
    results, gains = compute(y, c, b, w, group, fold)
    r = results[0]
    assert gains.shape == (3, 5, 4)
    assert (r["seed_wins"], r["fold_wins"]) == (2, 5)
    np.testing.assert_allclose([r["seed_mean_gain"], r["ci_low"], r["ci_high"]], [2] * 3)
    assert r["fold_wilcoxon_p"] == 0.0625


def test_transfer_probe_slice_matches_explicit_rows():
    from arch_probe import ridge

    rng = np.random.default_rng(16)
    x = rng.normal(size=(18, 6))
    x[:, -1] = 1.0
    y = 0.3 + x[:, 1] - x[:, 3]
    via_slice = ridge(x, y, slice(0, 11), slice(11, None))
    via_rows = ridge(x, y, np.arange(11), np.arange(11, 18))
    assert via_slice == via_rows
    # Independent primal ridge solution for the training rows.
    a = (x - x[:11].mean(0)) / x[:11].std(0).clip(min=1e-6)
    penalty = 0.12 * x.shape[1] * np.eye(x.shape[1])
    coef = np.linalg.solve(a[:11].T @ a[:11] + penalty, a[:11].T @ (y[:11] - y[:11].mean()))
    pred = a[11:] @ coef + y[:11].mean()
    assert via_slice["n"] == 7
    np.testing.assert_allclose(via_slice["mae"], abs(pred - y[11:]).mean(), atol=1e-12)


def test_ablation_gains_and_matching_seeds():
    from arch_eval import SEEDS
    from arch_finishcheck import ABLATIONS, contribution
    from arch_stats import draws

    y = np.arange(1.0, 101.0)[:, None]
    fold = np.arange(100) // 20
    w, _ = draws(np.arange(100) // 2, fold, 100)
    models = {}
    for mode, offset in zip(("full", *ABLATIONS), (2, 1, 2, 4, 5), strict=True):
        models[mode] = y + offset
        for seed in SEEDS:
            models[f"{mode}_{seed}"] = y + offset
    result = contribution("fixture", "C3", "affinity", [0], y, models, w, fold)
    assert len(result) == 16
    for row in result:
        sign = {"no_dir": -1, "no_graph": 0, "direct": 1, "no_heat": 1}[row["removed"]]
        assert np.sign(row["gain"]) == np.sign(row["ci_low"]) == np.sign(row["ci_high"]) == sign
        assert row["seed_wins"] == (3 if sign > 0 else 0)
        assert row["fold_p"] == (0.0625 if sign else 1.0)


def test_henry_missing_and_mismatch(tmp_path, monkeypatch):
    import arch_mix as mix
    import json
    monkeypatch.setattr(mix, "D", tmp_path)
    monkeypatch.setattr(mix, "O", tmp_path)
    packed = tmp_path / "extra_benchmarks" / C3 / "packed"
    packed.mkdir(parents=True)
    (packed / "splits.json").write_text(json.dumps({"train": ["a","b","c"]}))
    (tmp_path / (C3 + ".csv")).write_text("id,4,5,6\na,6,2,3\nb,3,1,2\nc,nan,1,1\n")
    audit = henry()
    assert (audit["paired"], audit["above_0055"], audit["max_relative"]) == (2,1,.5)


def test_exported_selectivity_uses_propane_over_propylene():
    from arch_net import henry_rows
    values = np.array([[1.5, 0.006, 0.004], [0.5, 0.002, 0.004]])
    rows = henry_rows(["first", "second"], [0, 2], values)
    assert [r["sample_id"] for r in rows] == ["first", "second"]
    assert [r["fold"] for r in rows] == [0, 2]
    for row in rows:
        assert row["selectivity"] == row["k_c3h8"] / row["k_c3h6"]
