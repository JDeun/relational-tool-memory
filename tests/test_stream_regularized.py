import unittest

import numpy as np
import rtm_carry_online_budget_stream_regularized as m


class RegularizationTests(unittest.TestCase):
    def test_prior(self):
        rng = np.random.default_rng(77)
        row = rng.random(149)
        z = rng.random((2, 25))
        z[:, 1:] *= z[:, :1]
        _, v, _, _, d = m.solver.unpack(row)
        expected = v @ (1 - z[:, 0]) ** 2 + d.mean(1) @ (z[:, 1:] ** 2).sum(1)
        self.assertAlmostEqual(-m.penalty(row) @ m.solver.features(z), expected)

    def test_priority(self):
        losses = np.array([1, 2, 0, 0, 1, 0, 3])
        means = np.array([10.0, 0, 1, 1 - 5e-13, 0, 0.95, 0])
        self.assertEqual(m.choose(losses, means), 3)

    def test_endpoints_and_holdout(self):
        rows = np.zeros((4, 149))
        rows[:, 1] = 1.0
        rows[:, 2] = 1.0
        rows[:, 3] = 0.4
        rows[:, 51] = 1.0
        tables = m.train(rows)
        np.testing.assert_allclose(tables[0, 0, :2], [0.5, 0.2])
        self.assertTrue((np.diff(tables[:, 0, 0]) >= 0).all())
        self.assertTrue((np.diff(tables[:, 0, 1]) <= 0).all())
        np.testing.assert_array_equal(tables[-1, :, 0], 1.0)
        np.testing.assert_array_equal(tables[-1, :, 1:], 0)
        with self.assertRaises(ValueError):
            m.fit(rows, np.zeros((4, 2, 6)))
