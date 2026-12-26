import unittest

import numpy as np
from rtm_repair_memodaycausesafe_policy import paths
from rtm_repair_memodaycausesafe_score import evaluate
from rtm_repair_memodaycausesafe_verify import check


class Safety(unittest.TestCase):
    def test_compare(self):
        n = 8
        rng = np.random.default_rng(964501)
        shape = (n, 2, 2, 2, 32)
        hard, cause, prior = [
            np.tile(rng.integers(3, size=shape, dtype=np.uint8), (1, 1, 1, 2, 1))
            for _ in range(3)
        ]
        cause[:] = cause[..., :1]
        prior[:] = np.where(prior[:, :1, :1, :1] > 0, 2, 0)
        seen = hard[..., :1] == 1
        seen[:, 1] = False
        inputs = (hard, cause, prior, np.broadcast_to(seen, hard.shape))
        policy = {"indices": paths(*inputs), "diverse": seen[..., 0]}
        truth = rng.choice([-1, 1], size=(n, 2, 32))
        labels = rng.random((16, 16, 2)) > 0.5
        scores = rng.normal(size=(2, 2, 24, 3, 3, 16, 16))
        result = evaluate(scores, policy, truth, labels)
        check(policy, result, inputs, truth, labels, scores)
        policy["indices"].flat[0] = 12
        with self.assertRaises(ValueError):
            evaluate(scores, policy, truth, labels)
