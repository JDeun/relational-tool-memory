import unittest

import numpy as np
import rtm_carry_online_budget_stream_shared as m


class SharedTests(unittest.TestCase):
    def test_matrix_identity(self):
        rng = np.random.default_rng(5379)
        rows = rng.normal(size=(7, 149))
        q = rng.random((2, 25))
        np.testing.assert_allclose(
            m.gains(m.matrix(rows), q.ravel()), rows @ m.old.features(q), atol=1e-13
        )
        with self.assertRaises(ValueError):
            m.matrix(rows[:, :-1])

    def test_opposite_optima(self):
        main = np.zeros((2, 149))
        main[:, 0] = [0, 0.25]
        main[:, 1] = [1, 0]
        main[:, 2] = 1
        guards = np.zeros((1, 149))
        guards[0, 0] = 1
        result = m.shared(main, guards, np.zeros((2, 25)), np.full((2, 2), 0.15))
        self.assertAlmostEqual(result["lower"], 0.0375)
        self.assertTrue(result["possible"])
        self.assertTrue(result["certified"])
        cert = result["certificate"]["fit"]
        cert["dual"] = [-1]
        with self.assertRaises(ValueError):
            m.audit(main.mean(0), guards, cert)
