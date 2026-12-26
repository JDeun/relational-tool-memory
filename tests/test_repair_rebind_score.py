"""Tests for the observable equivalence bound and predeclared decision gates."""

import unittest

import numpy as np
import rtm_repair_rebind_world as world
from rtm_repair_rebind_decision import decide
from rtm_repair_rebind_paths import contrasts
from rtm_repair_rebind_score import gap, mean


class SameBits(unittest.TestCase):
    def test_information_price(self):
        grid = np.linspace(-1, 1, 7)
        a, b = np.meshgrid(grid, grid)
        # Enumerate best actions with separate knowledge and with one common choice.
        separate = np.maximum(a, -a) / 2 + np.maximum(b, -b) / 2
        shared = np.maximum(a + b, -a - b) / 2
        np.testing.assert_allclose(gap(a, b), 0.21375 * (separate - shared))
        self.assertEqual(gap(a, a).max(), 0)
        self.assertAlmostEqual(gap(a, -a).max(), 0.21375)
        with self.assertRaises(ValueError):
            gap(a, b[0])

    def test_path_weighting(self):
        x = np.array([[2.0, 3.0, 4.0], [3.0, 5.0, 8.0]])
        use = np.array([[False, True, False], [True, False, True]])
        np.testing.assert_array_equal(mean(x, use), [3, 5.5])
        with self.assertRaises(ValueError):
            mean(x, use & False)
        y = np.zeros((2, 6, 5, 2, 32))
        y[:, 5] = 0.8
        y[:, 4] = 0.7
        y[:, 1] = 0.4
        level, delta = contrasts({"full": y * 0.5, "middle": y})
        self.assertAlmostEqual(level[0, 5, 0].mean(), 0.4)
        np.testing.assert_allclose(delta[:, 0, 1:], 0.4)
        np.testing.assert_allclose(delta[:, 1, 1:], 0.1)
        np.testing.assert_allclose(delta[:, 1, 0], 0.05)

    def test_scoped_screen(self):
        state = np.array([0.8, 0.8])
        center = np.full((2, 2, 5), -0.001)
        center[:, :, 1] = 0.001
        band = np.stack([center - 0.0001, center + 0.0001])
        self.assertTrue(decide(state, center, band)["general"])
        center[1, 1, 4] = -0.002
        screen = decide(state, center, band)
        self.assertFalse(screen["general"])
        self.assertTrue(screen["conditional"])
        band[0, 0, 1, 1] = 0
        self.assertFalse(decide(state, center, band)["conditional"])
        band[0, 0, 1, 1] = 0.0001
        state[0] = 0.79999
        self.assertFalse(decide(state, center, band)["conditional"])

    def test_same_sign_different_records(self):
        v = {
            "part": np.array([[0.25, 0], [-0.25, 0], [0.75, 0], [-0.75, 0]]),
            "reverse": np.array([1, 0, 3, 2]),
        }
        w = world.simulate({"mass": np.full((2, 4), 0.25)}, v)
        np.testing.assert_array_equal(w["reply"][1], w["reply"][4])
        np.testing.assert_array_equal(w["damage"][1], w["damage"][4])
        self.assertTrue(np.any(w["clean"][1] != w["clean"][4]))
        np.testing.assert_array_equal((w["selected"] >= 0).sum(-1), 360)
