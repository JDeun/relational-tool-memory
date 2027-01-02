import unittest

import numpy as np

from research.runtime.rtm_calibrated_safety import mix, vertices


class TestSafeMix(unittest.TestCase):
    def test_opposing_constraints(self):
        v = vertices(np.array([[0.01, -0.01], [-0.03, 0.01]]))
        np.testing.assert_array_equal(v, [[1, 0, 0]])

    def test_continuum(self):
        x = np.array([[0.5, -0.5], [0.7, -0.1]])
        actual = mix(np.array([0.1, 0.8]), [[0.1, 0.1], [0.4, 0.7]], x)
        np.testing.assert_allclose(actual, [[1, 0, 0], [0, 0.5, 0.5]])

    def test_exhaustive_grid_bound(self):
        rng = np.random.default_rng(5291)
        v = np.linspace(0, 1, 1001)
        edge = np.column_stack([v, 1 - v])
        for _ in range(30):
            l = rng.normal(size=(4, 2))
            perf = rng.random((2, 2))
            p = rng.random(8)
            choice = mix(p, perf, l)
            valid = (edge @ l.T >= -1e-12).all(1)
            gain = p[:, None] * perf[:, 1] - (1 - p[:, None]) * perf[:, 0]
            expected = np.max(gain @ edge[valid].T, axis=1, initial=0.0)
            self.assertTrue(((choice[:, 1:] * gain).sum(1) >= expected - 1e-12).all())
            self.assertTrue((choice[:, 1:] @ l.T >= -1e-12).all())

    def test_keep_on_tie(self):
        z = mix(np.array([0.5]), np.ones((2, 2)), np.zeros((1, 2)))
        np.testing.assert_array_equal(z, [[1, 0, 0]])
