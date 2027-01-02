import unittest

import numpy as np
from rtm_repair_memowitnessbudget_score import evaluate, p, probabilities
from rtm_repair_memowitnessbudget_verify import verify


class Budget(unittest.TestCase):
    def test_full(self):
        rng = np.random.default_rng(8015)
        z = rng.integers(-1, 2, (2, 3, 64, 2, 2, 2, 2, 2, 8), dtype=np.int8)
        z[..., 1, 0, :] = z[..., 0, 0, :]
        w = rng.integers(-1, 2, (64, 2, 2, 2, 2), dtype=np.int8)
        x = {
            "witness": w,
            "endpoints": z,
            "action": p.cal.policy(np.array([[5, 6], [1, 7]])),
        }
        a = {"tickets": p.assign()}
        y = evaluate(x, a)
        verify(x, a, y)
        np.testing.assert_allclose(
            y["calls"][:, 0], y["calls"][:, 1], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(y["calls"][:, 2:4], 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(y["calls"][:, 4], 0)

    def test_excess(self):
        t = p.assign()
        t[2, 1, 1, 0, :] = 2
        with self.assertRaises(ValueError):
            probabilities(t, None)
