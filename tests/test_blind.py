"""CPU-only regression tests for family isolation, scoring and physical outputs."""

import unittest

import numpy as np
import torch

from arch_net import pure
from blind_cross_data import alias_groups, assign
from blind_cross_fit import Head, partition
from blind_stats import estimates, flags
from q33_snapshot import separate_units


class TestExternalPanel(unittest.TestCase):
    def test_transitive_proxy(self):
        pairs = [("a", "1"), ("b", "1"), ("b", "2"), ("c", "2")]
        pairs += [(k, k) for k in "defgh"]
        families = alias_groups(pairs)
        self.assertEqual(families, alias_groups(reversed(pairs)))
        self.assertEqual(len(set(families.values())), 6)
        fold, load = assign(families)
        self.assertEqual(fold["a"], fold["c"])
        self.assertEqual(sum(load), 8)
        self.assertGreater(min(load), 0)

    def test_reject_cross_fold_family(self):
        f = np.arange(10) % 5
        for i in range(5):
            tr, val, ev = partition(f, f.copy(), i)
            self.assertEqual(sorted([*tr, *val, *ev]), list(range(10)))
            self.assertTrue((f[val] == (i + 1) % 5).all())
        with self.assertRaises(AssertionError):
            partition(f, np.zeros(10), 0)

    def test_missing_and_constant(self):
        y = np.array([2.0, 2.0, np.nan])
        w = np.array([[2, 1, 1], [0, 0, 3]])
        v = estimates(y, np.array([1.0, 4.0, 1000.0]), w)
        self.assertTrue(np.isnan(v[1]).all() and np.isnan(v[0, 1]))
        np.testing.assert_allclose(v[0, [0, 2, 3]], [4 / 3, 6, 2])

    def test_tail_ties_and_multiplicities(self):
        y = np.arange(44.0)
        z = y + np.r_[np.arange(39.0), [45, 45, 45, 45, 51]]
        weights = np.array([[1] * 44, [0, 3] * 22, [5] + [1] * 43])
        for w, v in zip(weights, estimates(y, z, weights), strict=True):
            a, b = np.repeat(y, w), np.repeat(z, w)
            e = np.sort(np.abs(a - b))
            expected = [
                e.mean(),
                1 - (e @ e) / ((a - a.mean()) ** 2).sum(),
                (e[-5:] ** 2).sum(),
                np.mean(e[e >= np.percentile(e, 95)] ** 2) ** 0.5,
            ]
            np.testing.assert_allclose(v, expected)

    def test_monotonicity_and_zero(self):
        v = flags(np.array([[0, 1, 2], [0.1, 0.1, 0.1], [1, 2, 1], [-1, 0, 1]]))
        self.assertEqual(
            (v["negative"], v["nonpositive"], v["decreasing"], v["bad"]), (1, 2, 1, 3)
        )

    def test_separate_methane(self):
        def curve(unit, value, p):
            entry = {
                "pressure": p,
                "species_data": [{"name": "Methane", "adsorption": value}],
            }
            return {
                "adsorptionUnits": unit,
                "temperature": 298,
                "pressureUnits": "bar",
                "isotherm_data": [entry],
            }

        raw = {
            "name": "marker",
            "isotherms": [curve("mol/kg", 0, 2.5), curve("cm3(STP)/cm3", 8, 35)],
            "heats": [],
        }
        self.assertEqual(
            separate_units(raw, "marker"),
            {"CH4_q_2.5": 0, "CH4_q_35_cm3STP_per_cm3": 8},
        )
        raw["isotherms"].append(curve("cm3(STP)/cm3", 5, 2.5))
        with self.assertRaises(AssertionError):
            separate_units(raw, "marker")

    def test_readout(self):
        torch.manual_seed(11)
        x = torch.randn(9, 299)
        for key, n in [("cof", 4), ("ppn", 2), ("zeolite", 2)]:
            y = torch.rand(9, n) + 0.2
            if key == "cof":
                y[:, 3] *= -1
                y[1, 1] = float("nan")
            model = Head(key, x, y).eval()
            result, sites = model(x, True)
            self.assertTrue(result.isfinite().all())
            a, b, h = [s.double() for s in sites]
            p = torch.tensor([0, 1e-13, 0.5, 1.0, 65.0, 100.0], dtype=torch.double)
            q, heat = pure(a, b, h, p)
            self.assertTrue(
                (q[:, 0] == 0).all() and (q.diff() >= 0).all() and (heat > 0).all()
            )
            torch.testing.assert_close(q[:, 1] / p[1], (a * b).sum(1))
            if key == "cof":
                self.assertTrue(
                    (result[:, 0] >= result[:, 2]).all() and (result[:, 3] < 0).all()
                )
            elif key == "ppn":
                torch.testing.assert_close(result, q[:, 3:5].float())
            else:
                torch.testing.assert_close(
                    result, torch.stack([heat[:, 0], (a * b).sum(1)], 1).float()
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
