import unittest

import numpy as np
import rtm_reliance_response as plan
import rtm_reliance_response_score as score


class TestResponse(unittest.TestCase):
    def setUp(self):
        self.p = np.array([0.0, 0.5, 1.0])
        self.clean = np.tile([[0.25, 0.25, 0.50], [0.50, 0.75, 0.75]], (3, 1, 1))
        self.u = score.forecast(self.clean, self.p)
        self.raw = np.tile([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], (3, 1, 1))

    def test_edges_and_constraints(self):
        z = plan.project(self.u, self.p, self.raw, self.clean)
        np.testing.assert_allclose(z[[0, 2]], self.clean[[0, 2]], atol=1e-14)
        np.testing.assert_allclose(score.forecast(z, self.p), self.u, atol=1e-14)
        self.assertTrue(np.all((z >= 0) & (z <= 1)))
        np.testing.assert_allclose(z[1].sum(-1), [1, 2])
        np.testing.assert_allclose(z[1, 0], [0.75, 0.0, 0.25], atol=1e-13)

    def test_idempotent(self):
        z = plan.project(self.u, self.p, self.clean, self.clean)
        np.testing.assert_allclose(z, self.clean, rtol=0, atol=1e-14)

    def test_bad_inputs(self):
        for prob in (
            np.array([-0.1, 0.4, 0.5]),
            np.array([np.nan, 0.4, 0.5]),
            np.ones(4),
        ):
            with self.assertRaises(ValueError):
                plan.project(self.u, prob, self.clean, self.clean)

    def test_symmetric_split(self):
        r = np.array([0.3, -0.4])
        e = np.array([0.05, 0.4])
        i = np.array([-0.1, -0.4])
        contrib = score.contributions(r, e, i)
        for k, x in enumerate((e, i)):
            other = (i, e)[k]
            expected = (
                r**2 - (r + x) ** 2 + (r + other) ** 2 - (r + x + other) ** 2
            ) / 2
            np.testing.assert_allclose(contrib[k], expected, atol=1e-14)
        np.testing.assert_allclose(contrib.sum(0), r**2 - (r + e + i) ** 2, atol=1e-14)
