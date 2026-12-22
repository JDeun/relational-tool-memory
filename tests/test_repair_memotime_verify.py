"""Chronology and conditional credit checks with synthetic margins only."""

import unittest

import numpy as np
import rtm_repair_memotime_verify as check


def _empty():
    return np.zeros((2, 32, 2, 2, 2, 2, 2, 7, 9))


class Chronology(unittest.TestCase):
    def test_bindings_ties_and_slip_exclusion(self):
        x = _empty()
        # For the Korean request with alias 0 and slip 1, the initial
        # record is from rule 1 and the check comes from rule 0.
        row = x[1, 12, 1, 0, 0, 1]
        row[1, 4, 5] = row[0, 1, 5] = 2
        row[1, 6, 5] = -1e-12
        row[0, 2, 5] = -2
        x[:, :, :, 0, 1] = 8
        result = check.choices(x)
        np.testing.assert_array_equal(result[1, 5, 12, 5, 1, 0], [1, 0, -1, 0, 1])
        np.testing.assert_array_equal(result[1, 5, 12, 5, 1, 1], [1, -1, 0, -1, -1])
        np.testing.assert_array_equal(result[0], 0)
        row[0, 1, 5] = -2
        with self.assertRaises(ValueError):
            check.choices(x)

    def test_latest_reliability(self):
        x = _empty()
        for world in (0, 1):
            x[..., world, 6, :7] = 1 - 2 * world
            x[..., world, 2, :7] = 1 - 2 * world
        y = check.recount(check.choices(x))
        np.testing.assert_allclose(y["accuracy"][1, 6, 0], [0.5, 0.8, 0.2, 0.8, 0.8])
        np.testing.assert_allclose(y["accuracy"][0, 0, 2], [0.5, 0.2, 0.8, 0.2, 0.2])
        np.testing.assert_array_equal(y["accuracy"][:, :, 1], 0.5)
        np.testing.assert_array_equal(y["passed"], False)
        np.testing.assert_array_equal(y["adjusted"], 1)

    def test_direction_signal_and_language_gate(self):
        x = _empty()
        # Signs alone are constant. The difference recovers the most recent
        # rule except in model 1's second language, where scores coincide.
        for world in (0, 1):
            x[..., world, 6, 0] = 2 - world
            x[..., world, 2, 0] = 2 - world
        x[1, :, 1] = 1
        z = {"choices": check.choices(x)}
        y = check.recount(z["choices"])
        result = check.verify(x, z, y)
        np.testing.assert_allclose(result["accuracy"][0, 0, :, 4], [0.8, 0.5, 0.2])
        np.testing.assert_allclose(result["accuracy"][1, 0, :, 4], [0.65, 0.5, 0.35])
        np.testing.assert_array_equal(result["adjusted"], 4 / 65536)
        np.testing.assert_array_equal(result["passed"], [True, False])
        y["passed"][1] = True
        with self.assertRaises(AssertionError):
            check.verify(x, z, y)
        y["passed"][1] = False
        z["choices"].flat[0] = 1
        with self.assertRaises(AssertionError):
            check.verify(x, z, y)

    def test_paired_styles(self):
        contrast = np.zeros((2, 32), dtype=np.int64)
        contrast[0, :8] = -1
        contrast[1, :10] = 1
        np.testing.assert_array_equal(check._adjusted(contrast), [2 / 256, 4 / 1024])
        contrast[:, 16:] = -contrast[:, :16]
        np.testing.assert_array_equal(check._adjusted(contrast), 1)
