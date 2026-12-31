import unittest

import numpy as np
import rtm_repair_memodaydory_sandpineauk as x
import torch


class Logged(unittest.TestCase):
    def test_randomized(self):
        pred = np.array([0.4, 0.5, 0.8])
        rewards = np.array([1, 0, 1])
        np.testing.assert_allclose(
            np.mean([x.adjusted(pred, i, r) for i, r in enumerate(rewards)], 0),
            rewards,
            atol=1e-14,
        )
        _, prior, _, data = x.prepare(268566001)
        w = torch.tensor(
            x.INIT + np.arange(8).reshape(2, 4) / 31, dtype=x.DT, requires_grad=True
        )
        (grad,) = torch.autograd.grad(x.cost(data, prior, w), w)
        direction = torch.arange(8, dtype=x.DT).reshape(2, 4) / 8
        delta = 1e-5 * direction
        diff = (
            x.cost(data, prior, w.detach() + delta)
            - x.cost(data, prior, w.detach() - delta)
        ) / 2e-5
        self.assertAlmostEqual(float(diff), float((grad * direction).sum()), places=5)

    def test_holdout(self):
        seed = 268566001
        params, info = x.fit(seed)
        self.assertEqual(info["n"], [384, 384])
        row = x.trial(seed, 7, params, "return")
        self.assertEqual(row["scores"]["memory"], row["scores"]["separate"])
        self.assertIn("conditional", row["scores"])
