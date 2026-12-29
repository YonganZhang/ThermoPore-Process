import numpy as np
from scipy.stats import wilcoxon

from arch_core_compare import curve_flags, physical, signed_rank
from arch_eval import score
from arch_stats import draws, resample


def test_five_fold_exact():
    for d in ([1, -2, 3, 4, 5], [-1, -2, -3, -4, -5], [1, 2, 3, 4, 5]):
        test = signed_rank(d)
        expected = wilcoxon(d, alternative="two-sided", method="exact")
        assert test["W"] == expected.statistic and test["p_two_sided"] == expected.pvalue
    assert signed_rank(np.ones(5))["p_two_sided"] == 0.0625
    assert signed_rank([0, 0, 0, 0, 0])["p_two_sided"] == 1
    assert signed_rank([1, -1, 0, 2, 0])["p_two_sided"] == 0.75


def test_incomplete_curve():
    values = np.array([[[2, np.nan, 1], [0, 1, 2]], [[-1, 1, 2], [0, 1, 0]], [[0, 1, 2], [0, 1, 2]]])
    valid, neg, dec = curve_flags(values)
    assert dec.any(2)[0, 0] and not valid.all(2)[0, 0] and neg.sum() == 1
    tables, details = physical(
        {"a": values.reshape(3, 6), "b": np.zeros((3, 6))}, list("abc"), list("xyz"), [0, 1, 2]
    )
    common, observed = [
        r for r in tables if r["gas"] == "either" and r["model"] == "a" and r["tolerance"] == 0
    ]
    assert common["n_ids"] == 2 and common["any_bad_ids"] == 1
    assert observed["n_ids"] == 3 and observed["any_bad_ids"] == 2
    assert observed["incomplete_ids"] == 1 and len(details) == 3


def test_bootstrap_matches_expansion():
    fam = np.array(["a", "a", "b", "c", "d", "e", "f", "g"])
    fold = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    w, _ = draws(fam, fold, 50)
    assert np.all(w[:, 0] == w[:, 1])
    assert np.all(w[:, [0, 2, 3]].sum(1) == 3) and np.all(w[:, 4:].sum(1) == 4)
    y = np.arange(16, dtype=float).reshape(8, 2)
    z = y + np.array([[0, 1], [9, 1], [2, 9], [7, 9], [0, 3], [1, 2], [0, 1], [0, 3]])
    y[0, 1] = np.nan
    explicit = []
    for weights in w:
        ix = np.repeat(np.arange(len(fam)), weights)
        explicit.append(score(y[ix], z[ix]))
    np.testing.assert_allclose(resample(y, z, w), explicit, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    test_five_fold_exact()
    test_incomplete_curve()
    test_bootstrap_matches_expansion()
    print("3 CPU checks passed")
