"""Synthetic probes to separate cause switches from repeated delivery faults."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import rtm_repair_probequality_verify as audit


class ProbeQualityVerify(unittest.TestCase):
    def setUp(self):
        # L never leaks. E leaks on four out of seven previous agreements.
        # Current targets both equal u in L and -u in E, allowing a simple
        # independent test of true-world accuracy for a u*z controller.
        self.count = np.zeros((2, 4, 4, 2), int)
        self.count[0, 3, 3, 0] = 7
        self.count[1, 0, 3] = [3, 4]
        self.count[0, 0, 1, 0] = 1
        self.count[0, 3, 2, 0] = 1
        self.count[1, 3, 1, 0] = 1
        self.count[1, 0, 2, 0] = 1
        self.counts = np.array(
            [
                (a, b, m - a - b)
                for m in (8, 32)
                for b in range(m + 1)
                for a in range(m - b + 1)
            ]
        )

    def test_independence_and_exact_copy(self):
        pair, mass = audit.enumerate_law(self.count)
        self.assertTrue((pair[:, 0] == pair[0, 0]).all())
        self.assertEqual(pair[0, 0, 0], Fraction(12, 175))
        self.assertEqual(pair[0, 1, 0], Fraction(8, 49))
        self.assertEqual(pair[1, 1, 0], Fraction(116, 1225))
        self.assertEqual(pair[1, 2, 0], Fraction(4, 35))
        self.assertEqual(pair[2, 2, 0], Fraction(2, 7))
        self.assertEqual(pair[2, 2, 1], 0)
        np.testing.assert_array_equal(mass[1], mass[2])
        np.testing.assert_allclose(mass[:, :, 0].sum(-1), 2 / 7, atol=1e-14, rtol=0)

    def test_unidentifiable_lag_and_persistent_error(self):
        pair, _ = audit.enumerate_law(self.count)
        weights, post, select = audit.histories(self.counts, pair)
        self.assertTrue((post[0] == 0.5).all())
        self.assertTrue((post[2, self.counts[:, 1] > 0] == 1).all())
        np.testing.assert_allclose(select[:, :, 0], 0.5, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(select[2, :, 2], [0, 0])
        np.testing.assert_allclose(weights[0, :, 2], weights[2, :, 2], atol=0, rtol=0)

    def test_actual_controller_and_pilot_averaging(self):
        pair, _ = audit.enumerate_law(self.count)
        _, post, select = audit.histories(self.counts, pair)
        choice = np.zeros(audit.PANEL, dtype=np.int8)
        for u in (0, 1):
            choice[:, 0, :, :, :, u] = (2 * u - 1) * np.array([-1, 1])
        # Reader 1 abstains unless every historic pair agrees.
        active = np.tile(self.counts[:, 1] == 0, 3)
        choice[:, 1, :1818] = (
            choice[:, 0, :1818] * active[:, None, None, None, None, None]
        )
        policy = {"choice": choice, "post": post, "counts": self.counts}
        rate = np.full((2, 6, 3, 2, 3, 64), 0.5)
        for world, hit in enumerate((159 / 350, 27 / 70, 27 / 70)):
            rate[:, 0, world] = hit
            for design in range(3):
                for index, size in enumerate((8, 32)):
                    same = float(1 - pair[world, design, 1])
                    rate[:, 1, world, index, design] = 0.5 + (hit - 0.5) * same**size
        side = np.arange(64) % 2
        with patch.object(audit.tickets, "requested", return_value=(side, None)):
            result = audit.verify(
                {},
                self.count,
                {"pattern": pair.astype(float)},
                policy,
                {"rate": rate, "selectB": select},
            )
            self.assertEqual(result["checked"], 13824)
            self.assertTrue(result["passed"])
            self.assertLess(result["maxError"], 1e-13)

    def test_invalid_histories_and_missing_state(self):
        pair, _ = audit.enumerate_law(self.count)
        self.counts[2] = self.counts[1]
        with self.assertRaises(ValueError):
            audit.histories(self.counts, pair)
        self.count[1, :, 2] = 0
        with self.assertRaises(ValueError):
            audit.enumerate_law(self.count)
