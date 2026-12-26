"""R1878. Check empty and tied active states and delivery isolation."""

import unittest

import numpy as np
import rtm_carry_probe_relative as trial


class RelativeTests(unittest.TestCase):
    def test_zero_and_tie(self):
        m = np.array(
            [[1.0, 0, 0], [0, 0.5, 0.5], [0, 1, 0], [0, 0, 1], [0.5, 0.1, 0.4]]
        )[..., None]
        a = np.stack([m, m[::-1]])
        g = trial.gates(a, a, m)
        np.testing.assert_allclose(g[0, 0], [0.5, 0.5, 0.0, 1.0, 0.8])
        np.testing.assert_array_equal(g[0, -1], [0, 0, 0, 1, 1])
        np.testing.assert_allclose(g[0, -2], [0.0, 0.5, 0.0, 1.0, 0.4])

    def test_isolation(self):
        rng = np.random.default_rng(187801)
        a, b, m = rng.dirichlet(np.ones(6), size=(3, 2, 8)).reshape(3, 2, 8, 3, 2)
        original = trial.gates(a, b, m[0])
        swapped = trial.gates(a[::-1], b[::-1], m[0])
        np.testing.assert_array_equal(original, swapped[::-1])
        np.testing.assert_array_equal(original[:, 0], swapped[:, 0])
        self.assertFalse(np.array_equal(original[:, 1], swapped[:, 1]))
