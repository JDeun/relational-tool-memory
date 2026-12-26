import unittest

import numpy as np
from rtm_repair_memodaycausedp_score import count, evaluate
from rtm_repair_memodaycausedp_verify import verify


class Effects(unittest.TestCase):
    def test_assignments(self):
        n = 8
        rng = np.random.default_rng(964201)
        policy = {}
        for key in ("ticks", "cause", "prior"):
            values = rng.integers(3, size=(2, n, 2, 2, 2, 32), dtype=np.uint8)
            if key == "cause":
                values[:] = values[..., :1]
            policy[key] = np.tile(values, (1, 1, 1, 1, 2, 1))
        scores = rng.normal(size=(2, 2, 24, 3, 3, 16, 16))
        labels = rng.integers(2, size=(16, 16, 2)).astype(bool)
        truth = rng.choice([1, -1], size=(n, 2, 32))
        ns = rng.integers(100, 9999, size=(n, 2, 2, 4, 2, 2))
        data = count(scores, policy, truth, labels)
        data.update(evaluate(data, ns))
        verify(data, scores, tuple(policy.values()), truth, labels, ns)
        data["gain"].flat[1] += 1
        with self.assertRaises(AssertionError):
            verify(data, scores, tuple(policy.values()), truth, labels, ns)
