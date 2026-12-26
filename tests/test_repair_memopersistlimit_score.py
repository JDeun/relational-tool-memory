import unittest

import numpy as np
import rtm_repair_memopersistlimit_score as s


class Max(unittest.TestCase):
    def test_order(self):
        a = np.zeros((2, 64, 5, 9, 3))
        a[:, ::2, ..., 0] = 1
        a[:, 1::2, ..., 1] = 1
        x = {"accuracy": a, "rates": s.p.RATES}
        b = {"summary": np.full((2, 10), 0.5)}
        y = s.evaluate(x, b, b)
        np.testing.assert_allclose(y["upper"][:, :2], 0.5)
        np.testing.assert_allclose(y["upper"][:, 2], 1)
        np.testing.assert_allclose(y["shared"], 0)
        with self.assertRaises(ArithmeticError):
            s.evaluate(x, {"summary": b["summary"] + 0.2}, b)

    def test_separate(self):
        a = np.zeros((1, 64, 5, 2, 3))
        a[..., 0, 0] = 1
        a[..., 1, 1] = 1
        x = s.limits(a, s.p.RATES)
        np.testing.assert_allclose(x[..., 0] - x[..., 1], 0)
        np.testing.assert_allclose(
            s.limits(a[..., :1, :] - a[..., 1:, :], s.p.RATES), 1
        )
        with self.assertRaises(ValueError):
            s.limits(a[..., 0], s.p.RATES)
