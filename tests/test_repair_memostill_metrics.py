import unittest

import numpy as np
from rtm_repair_memostill_metrics import budget, main, selected, trust


def _rows(group, seed):
    """Expand complete bilingual families, then restore original request order."""
    ids = np.stack([np.flatnonzero(group % 16 == i) for i in range(16)])
    draw = np.random.default_rng(seed).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    rows = np.sort(ids[draw].reshape(4096, 256), axis=1)
    return np.vstack((np.arange(256), rows))


def _compare(result, rates):
    np.testing.assert_allclose(result["delta"], rates[0], atol=1e-12, rtol=0)
    interval = np.quantile(rates[1:], [0.025, 0.975], axis=0).T
    np.testing.assert_allclose(result["interval"], interval, atol=1e-12, rtol=0)


class StillMetricsTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8350)
        self.group = self.rng.permutation(np.arange(256) % 32)

    def test_main_soft_excluded_and_preservation_required(self):
        s = np.zeros((256, 10), dtype=bool)
        s[:, [0, 5]] = True
        z = main(s, self.group, True)
        self.assertTrue(z["improved"] and z["internal"])
        np.testing.assert_array_equal(z["delta"], [1, 1, 1, 1, 0, 1])
        self.assertFalse(main(s, self.group, False)["improved"])
        s[:, 9] = True
        self.assertFalse(main(s, self.group, True)["internal"])

    def test_main_strata_and_reselection(self):
        s = self.rng.random((256, 10)) < 0.5
        s[:, 6:] = False
        s[:, 6] = self.group % 2 == 0
        s[:, 7] = ~s[:, 6]
        z = main(s, self.group, True)
        np.testing.assert_array_equal(z["counts"], s.sum(axis=0))
        rates = s[_rows(self.group, 835004)].mean(axis=1)
        rivals = np.column_stack((rates[:, 1:6], rates[:, 6:].max(axis=1)))
        _compare(z, rates[:, :1] - rivals)

    def test_trust_weights_and_valid_loss(self):
        s = np.zeros((256, 2, 7), dtype=bool)
        s[:, :, 0] = True
        s[:, 0, 1] = True
        s[:, 1, 4] = True
        z = trust(s, self.group)
        np.testing.assert_allclose(z["expected"], [1, 0.9, 0, 0, 0.1, 0, 0])
        np.testing.assert_allclose(z["sensitivity"][:, 1], [1, 0.75, 0.5, 0])
        self.assertTrue(z["improved"] and z["internal"])
        s[:6, 0, 0] = False
        z = trust(s, self.group)
        self.assertEqual(z["loss"], 6 / 256)
        self.assertTrue(z["delta"][0] > 0.02)
        self.assertFalse(z["improved"] or z["internal"])

    def test_trust_reselects_best_on_each_side(self):
        s = self.rng.random((256, 2, 7)) < 0.5
        z = trust(s, self.group)
        np.testing.assert_array_equal(z["counts"], s.sum(axis=0))
        per_request = np.average(s, axis=1, weights=(9, 1))
        rates = per_request[_rows(self.group, 835604)].mean(axis=1)
        best = np.column_stack((rates[:, 1:4].max(axis=1), rates[:, 4:].max(axis=1)))
        _compare(z, rates[:, :1] - best)

    def test_budget_matches_explicit_sorting_with_tied_copies(self):
        gap = self.rng.integers(4, size=(256, 3)).astype(float)
        one, two = self.rng.random((2, 256, 4)) < 0.5
        z = budget(gap, one, two, self.group)
        flags = selected(gap)
        rows = _rows(self.group, 835904)
        observed = np.empty((len(rows), 8))
        observed[:, 1] = (0.75 * one[:, 0] + 0.25 * two[:, 0])[rows].sum(axis=1)
        for k, values in enumerate((gap[:, 0], -gap[:, 0], gap[:, 1], gap[:, 2])):
            index = np.argsort(values[rows], axis=1, kind="stable")
            ordered = np.take_along_axis(rows, index, axis=1)
            np.testing.assert_array_equal(
                np.flatnonzero(flags[:, k]), np.sort(ordered[0, :64])
            )
            totals = two[ordered[:, :64]].sum(1) + one[ordered[:, 64:]].sum(1)
            observed[:, (0, 2, 3, 4)[k]] = totals[:, 0]
            if k != 1:
                direct = max(1, k)
                observed[:, direct + 4] = totals[:, direct]
        np.testing.assert_array_equal(z["counts"], observed[0])
        rivals = np.column_stack((observed[:, 1:5], observed[:, 5:].max(axis=1)))
        _compare(z, (observed[:, :1] - rivals) / 256)

    def test_budget_gates(self):
        one = np.zeros((256, 4), dtype=bool)
        two = np.zeros_like(one)
        two[:64, 0] = True
        group = np.arange(256) % 32
        gap = np.arange(256, dtype=float)
        gaps = np.column_stack((gap, gap[::-1], gap))
        z = budget(gaps, one, two, group)
        self.assertTrue(z["improved"])
        self.assertFalse(z["combined"] or z["internal"])
        gaps[:, 2] = gap[::-1]
        self.assertTrue(budget(gaps, one, two, group)["internal"])

    def test_invalid_shapes_groups_and_gaps(self):
        with self.assertRaises(ValueError):
            main(np.ones((256, 10), bool), self.group % 16, True)
        with self.assertRaises(ValueError):
            trust(np.zeros((256, 7, 2), bool), self.group)
        for bad in (-1.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                selected(np.full((256, 3), bad))
