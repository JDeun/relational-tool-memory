import unittest

import numpy as np
import rtm_repair_forward_verify as v


class Audit(unittest.TestCase):
    def test_aggregate(self):
        rng = np.random.default_rng(7374)
        idx = rng.permutation(np.array(list(np.ndindex(8, 2, 8))))
        truth = rng.choice([-1, 1], 128) * np.array([[1], [-1]])
        f = {
            "passed": np.array([True, False]),
            "raw": rng.integers(-1, 2, (2, 4, 2, 128, 252), dtype=np.int8),
        }
        v.compare(
            v.counts(idx, truth, f["raw"], f["passed"]), v.s.integrate(idx, truth, f)
        )

    def test_fail(self):
        with self.assertRaises(ValueError):
            v.counts(np.zeros((128, 3)), np.ones((2, 128)), np.zeros(1), np.ones(2))
