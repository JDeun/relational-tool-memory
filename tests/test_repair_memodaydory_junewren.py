import unittest

import numpy as np
import rtm_repair_memodaydory_junewren as t


class History(unittest.TestCase):
    def test_forecast(self):
        u = np.array([[1.0, 9.0], [4.0, 1.0], [0.0, 1.0]])
        v = t.forecast(u, 0.0)
        np.testing.assert_allclose(v, [0.1, 0.5, 0.2])
        u[2] = [1, 0]
        np.testing.assert_array_equal(t.forecast(u, 0.0), v)

    def test_statement(self):
        x, y = t.prepare(np.random.default_rng(86110), 2, 58)
        self.assertEqual(y[0].sum(), 16)
        self.assertTrue(np.all(x[0].sum((2, 3)) > 0))
