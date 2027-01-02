"""Synthetic fixed-opponent ceilings and unweighted mismatch counts."""

import unittest

import numpy as np
from rtm_repair_onebound_check import audit


class OneBoundCheck(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7251)
        self.index = self.rng.permutation(
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        )
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = np.zeros((2, 4, 68, 128), np.int8)
        self.grid = np.zeros((2, 4, 81, 128), np.int8)
        self.state = np.zeros((17, 4, 2, 2, 2, 16), np.int8)
        self.mass = self.rng.dirichlet(np.ones(17), size=(5, 5))

    def report(self):
        return audit(self.index, self.bank, self.grid, self.state, self.mass)

    def test_gain_and_action_mapping(self):
        for m, cols in enumerate(((18, 20), (27, 30))):
            self.bank[m, :, 45] = self.truth
            self.bank[m, :, 46] = -self.truth
            self.grid[m, :, cols[0]] = self.truth
            self.grid[m, :, cols[1]] = -self.truth
        result = self.report()
        self.assertEqual(set(result), {"upper", "clean", "mismatch", "favorable"})
        for values in result.values():
            np.testing.assert_array_equal(values, [0, 0])

    def test_clean_ties_and_unreachable_states(self):
        self.bank[:, :, 45] = self.truth
        self.grid[:, 0, 20] = -self.truth
        self.bank[:, 0, 46] = self.truth
        self.bank[1, 1, 46] = self.truth
        self.grid[1, 1, 30] = -self.truth
        self.state.fill(1)
        result = self.report()
        np.testing.assert_array_equal(result["clean"], [1, 0.5])
        np.testing.assert_allclose(result["upper"], [0.5, 1], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(result["mismatch"], [640, 768])
        np.testing.assert_array_equal(result["favorable"], [512, 512])
        # A changed decision that only hurts the internal action still
        # contributes to mismatches. Bypass preserves a zero gap.
        self.bank[0, 2, 45] = -self.truth
        result = self.report()
        np.testing.assert_array_equal(result["mismatch"], [640, 768])
        np.testing.assert_array_equal(result["favorable"], [384, 512])

    def test_weighting_against_scalar_error_enumeration(self):
        self.bank[:] = self.rng.integers(-1, 2, size=self.bank.shape)
        self.grid[:] = self.rng.integers(-1, 2, size=self.grid.shape)
        self.grid[:, :, 0] = self.bank[:, :, 13]
        self.state[:] = self.rng.integers(0, 4, size=self.state.shape)
        result = self.report()
        slots = self.index[:, :2] @ [2, 1]
        for model, refs in enumerate(((0, 18, 20), (0, 27, 30))):
            best = np.zeros((4, 128))
            mismatches = 0
            for b, r in zip((13, 45, 46), refs, strict=True):
                x = self.bank[model, :, b]
                y = self.grid[model, :, r]
                mismatches += np.count_nonzero(x != y)
                internal = np.where(x == 0, 0.5, x == self.truth)
                external = np.where(y == 0, 0.5, y == self.truth)
                best = np.maximum(best, internal - external)
            expected = 0
            for j, k, w, v, b, t in np.ndindex(5, 17, 4, 2, 2, 2):
                prob = self.mass[0, j, k] / 10 * (0.7, 0.1, 0.1, 0.1)[w]
                prob *= (0.8, 0.2)[b] * ((1 - j / 4) * (0.8, 0.2)[t] + j / 4 * (t == b))
                final = self.state[k, w, v, b, t, slots]
                expected += prob * best[final, np.arange(128)].mean()
            self.assertAlmostEqual(result["upper"][model], expected, places=13)
            self.assertEqual(result["clean"][model], best[0].mean())
            self.assertEqual(result["mismatch"][model], mismatches)
            self.assertEqual(result["favorable"][model], np.count_nonzero(best))

    def test_invalid_inputs(self):
        self.bank[0, 0, 13, 0] = 1
        with self.assertRaisesRegex(ValueError, "Bypass"):
            self.report()
        self.bank.fill(0)
        for arr in self.index, self.bank, self.grid, self.state, self.mass:
            old = arr.flat[0]
            arr.flat[0] = 10
            with self.assertRaises(ValueError):
                self.report()
            arr.flat[0] = old
