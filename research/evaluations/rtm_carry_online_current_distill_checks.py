"""Tests for teacher weighting, empty bins, and the meaning of equivalence."""

import unittest

import numpy as np
import rtm_carry_online_current_distill_score as score


class Tables(unittest.TestCase):
    def test_weighting_and_empty_bins(self):
        x = np.full((3, 9, 8), 0.5)
        s = np.broadcast_to(np.arange(8, dtype=float), x.shape).copy()
        s[:, 0] += 2
        tab = score.frozen.tables(x, s)
        np.testing.assert_allclose(tab["bounds"], 0.5)
        np.testing.assert_allclose(tab["ordinal"], np.arange(8) + 1.0)
        self.assertAlmostEqual(tab["constant"], 4.5)
        np.testing.assert_allclose(tab["joint"][:, -1], tab["ordinal"])
        tab["joint"][:, 0] = 3
        tab["joint"][:, 7] = 7
        got = score.frozen.apply(tab, x)
        np.testing.assert_array_equal(got[-1], 3)
        np.testing.assert_array_equal(score.frozen.apply(tab, x + 0.01)[-1], 7)

    def test_equivalence(self):
        row = {
            "net": {"bounds": [-1e-4, 1e-4]},
            "agreement": 0.95,
            "change": {"mean": 1},
            "fault": {"mean": 1},
        }
        rows = {"joint": row}
        self.assertEqual(
            score.assess(rows),
            {"prediction": True, "equivalent": False, "incremental": False},
        )
        row["net"]["bounds"] = [1e-6, 1e-5]
        self.assertEqual(
            score.assess(rows),
            {"prediction": False, "equivalent": True, "incremental": True},
        )
        row["change"]["mean"] = -1e-9
        self.assertFalse(score.assess(rows)["incremental"])
