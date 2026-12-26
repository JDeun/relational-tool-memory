"""When must histories depend on the query?"""

import unittest

import numpy as np
import rtm_repair_source_pairs as check


class TestSourceChoice(unittest.TestCase):
    def test_independent_clean_sources(self):
        p = np.array([0.5, 0.5])
        d = np.array([0.5, -0.5])
        s = np.array([1, -1])
        actual = check.route.bound.bound(p, d, s)
        np.testing.assert_allclose(actual, [0.5, 0.5, 0.5, 1.0, 1.0])
        np.testing.assert_allclose(check.joint(p, d, s), [0.5, 0.5, 1.0, 1.0, 0.0, 1.0])

    def test_nonuniform_population_with_zero_and_skew(self):
        p = np.array([0.0, 0.125, 0.125, 0.75])
        d = np.array([0.0, 0.1, 0.05, -0.15])
        s = np.array([0, 1, 1, -1])
        same, other, best, opt, frozen = check.route.bound.bound(p, d, s)
        np.testing.assert_allclose(
            check.joint(p, d, s),
            [same, other, opt, frozen, 0.0, 1.0],
            atol=1e-14,
            rtol=0,
        )
        self.assertEqual(best, max(same, other))
        self.assertNotAlmostEqual(same, other)

    def test_wrong_source_makes_prediction_uninformative(self):
        v = np.array([[1, -1], [-1, 1], [0, 0]])
        acc, scores = check.route.route(v, np.array([1, -1]), np.array([1.0, 0.5]))
        np.testing.assert_allclose(acc, [1, 0, 0.5])
        np.testing.assert_allclose(
            scores, [[0.8275, 0.720625], [0.61375, 0.61375], [0.720625, 0.6671875]]
        )

    def test_posterior_means_are_not_uniformly_weighted(self):
        x = np.array([0.5, -0.25, 0.1])
        p = np.array([0.3, 0.6, 0.1])
        y = np.array([-0.25, 0.7])
        q = np.array([0.7, 0.3])
        self.assertAlmostEqual(
            check.route.bound.absolute(x, p, y, q), p @ abs(x[:, None] - y) @ q
        )
