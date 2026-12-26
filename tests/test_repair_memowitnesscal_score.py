import unittest

import numpy as np
from rtm_repair_memowitnesscal_policy import policy
from rtm_repair_memowitnesscal_score import evaluate, routes
from rtm_repair_memowitnesscal_verify import verify


class Weighted(unittest.TestCase):
    def test_exact_check(self):
        rng = np.random.default_rng(8009)
        votes = rng.integers(-1, 2, (2, 3, 64, 2, 2, 2, 2, 2, 8), dtype=np.int8)
        w = rng.integers(-1, 2, (64, 2, 2, 2, 2), dtype=np.int8)
        x = {
            "endpoints": votes,
            "witness": w,
            "action": policy(np.array([[4, 5], [2, 10]])),
        }
        y = evaluate(x)
        self.assertEqual(y["adjusted"].shape, (2, 35))
        verify(x, y)

    def test_always(self):
        total, new, changed = routes(np.ones((13, 13, 13, 2, 3, 5)))
        np.testing.assert_allclose(total.sum(0), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(new.sum(0), 1, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(changed, 0)
