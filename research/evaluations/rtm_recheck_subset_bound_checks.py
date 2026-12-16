"""R929. The projection must work on vertices, faces and rank-deficient hulls."""

import unittest

import numpy as np
from rtm_recheck_subset_bound import certify


class HullTests(unittest.TestCase):
    def test_interior(self):
        a, w, g = certify(np.eye(4), np.zeros(4))
        np.testing.assert_allclose(a, [0, 0.75, 1], atol=1e-12)
        np.testing.assert_allclose(w, np.full(4, 0.25))
        self.assertLess(g, 1e-12)

    def test_identical_and_collinear(self):
        a, _, g = certify(np.full((4, 5), 0.7), np.ones(5))
        np.testing.assert_allclose(a, 0, atol=1e-12)
        self.assertLess(g, 1e-12)
        x = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
        a, _, _ = certify(x, np.zeros(2))
        np.testing.assert_allclose(a, [0, 0.5, 1], atol=1e-12)

    def test_edge_target(self):
        a, w, _ = certify(np.array([[1], [0], [0.1], [0.6]]), np.ones(1))
        np.testing.assert_array_equal(w, [1, 0, 0, 0])
        np.testing.assert_allclose(a, 0.16, atol=1e-12)
