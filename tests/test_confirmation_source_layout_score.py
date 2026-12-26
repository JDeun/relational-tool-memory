import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout_score as m
import rtm_carry_online_budget_confirmation_source_probe_score as probe
import rtm_carry_online_budget_confirmation_source_split as split


class LayoutScore(unittest.TestCase):
    def setUp(self):
        self.rows = (
            np.random.default_rng(5644).permutation(split.grid()).astype(np.int8)
        )
        self.truth = np.zeros((2, len(self.rows), 3, 2))
        self.original = np.full((3, 6, 4913, 4), 0.5)
        self.recent = np.full((3, 6, 2673, 4), 0.5)
        self.rates = np.array([[0.23, 0.67], [0.2, 0.8], [0.49, 0.51], [0.01, 0.99]])
        self.reference = np.zeros((4, 3, 3, 3))
        self.reference[1:, :, 2, :2] = 0.25
        self.idx = []
        for y, row in enumerate(((3, 4, 8, 0), (5, 2, 0, 8))):
            idx = np.flatnonzero((self.rows == row).all(1)).item()
            self.idx.append(idx)
            self.truth[0, idx, y, y] = 0.25
            self.truth[0, idx, 2, y] = 0.25
            self.truth[1, idx, y, y] = 0.2
            self.truth[1, idx, 2, 1 - y] = 0.3
            self.recent[:, 0, 7 * 81 + (8 if y else 72), 0] = 0.7 if y else 0.3
            # The cut arm ties hidden. It is a diagnostic outside the unique gate.
            self.recent[:, 4] = self.recent[:, 0]
            self.original[:, 4, row[0] * 289 + row[1] * 17 + 8, 0] = y

    def panel(self, cost):
        return m.evaluate(
            self.truth,
            self.rows,
            self.rates,
            cost,
            self.original,
            self.recent,
            self.reference,
        )

    def test_common_history_indices_and_pooled_gate(self):
        doc, raw = self.panel(0.3)
        json.dumps(doc, allow_nan=False)
        self.assertEqual(raw["scores"].shape, (3, 3, 2, 6, 3))
        self.assertEqual(doc["transferCount"], [3, 0, 3])
        self.assertEqual(doc["uniqueCount"], [3, 0, 3])
        self.assertTrue(doc["transfer"])
        self.assertTrue(doc["unique"])
        np.testing.assert_allclose(raw["scores"][0, :, 1, 0, 0], [0.09, 0.33, 0.21])
        np.testing.assert_allclose(raw["scores"][1, :, 0, 4, 0], [0, 0.6, 0.3])
        np.testing.assert_allclose(raw["gains"][2, :, 1, 1], [0.16, -0.08, 0.04])
        np.testing.assert_array_equal(raw["reference"], self.reference[1:, :, 2])
        np.testing.assert_array_equal(doc["means"]["scores"], raw["scores"].mean(0))
        np.testing.assert_array_equal(doc["flags"]["unique"], raw["unique"])

    def test_ignoring_history_still_uses_fitted_probe_rule(self):
        cost = 0.03
        _, raw = self.panel(cost)
        np.testing.assert_array_equal(raw["ignore"][:, 2, 2], [1, 0, 1])
        for seed, q in enumerate(self.rates[1:]):
            law = self.truth.mean(0)[self.idx]
            for arm, p in ((0, [0.3, 0.7]), (3, [0.5, 0.5])):
                expected = probe.evaluate(law, p, q, self.rates[0], cost, 1)
                np.testing.assert_allclose(raw["scores"][seed, 2, 1, arm], expected)
            np.testing.assert_allclose(
                raw["scores"][seed, :, 1, 3], raw["ignore"][seed]
            )

    def test_unique_requires_transfer_strict_wins_and_all_seeds(self):
        scores = np.full((3, 3, 2, 6, 3), 0.25)
        scores[:, :, 1, 0] = [0, 0, 1]
        ignore = np.full((3, 3, 3), m.MARGIN)
        reference = np.full_like(ignore, 0.25)
        flags = m._compare(scores, ignore, reference)
        self.assertTrue(flags["unique"].all())
        ignore[0, 2, 1] = np.nextafter(m.MARGIN, 0)
        scores[1, 2, 1, 5, 0] = 0
        reference[2, 2, 1] = 0
        flags = m._compare(scores, ignore, reference)
        np.testing.assert_array_equal(flags["transfer"][:, 2], [False, True, True])
        self.assertFalse(flags["unique"][:, 2].any())
        self.assertTrue(flags["wins"][0, 2].all())
        self.assertFalse(flags["wins"][1, 2, m.CONTROLS.index("reset")])
        self.assertFalse(flags["wins"][2, 2, m.CONTROLS.index("reference")])
        self.recent[1, 2] = self.recent[1, 0]
        doc, raw = self.panel(0.3)
        self.assertTrue(doc["transfer"])
        self.assertFalse(doc["unique"])
        self.assertEqual(doc["uniqueCount"][2], 2)
        np.testing.assert_array_equal(raw["unique"][:, 2], [True, False, True])

    def test_reject_invalid_panels_and_incomplete_grid(self):
        self.original[0, 4, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.panel(0.1)
        self.original[0, 4, 0, 0] = 0.5
        self.rows[1] = self.rows[0]
        with self.assertRaises(ValueError):
            self.panel(0.1)
        self.rows = split.grid()
        self.reference = self.reference[1:]
        with self.assertRaises(ValueError):
            self.panel(0.1)


if __name__ == "__main__":
    unittest.main()
