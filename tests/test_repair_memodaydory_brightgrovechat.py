import unittest

import numpy as np
import rtm_repair_memodaydory_brightgrovechat as x
import torch


class Conditional(unittest.TestCase):
    def test_gradient(self):
        _, prior, traces = x.h.training(268366001)
        traces = traces[:2]
        data = [
            (*row, t)
            for row, t in zip(x.c.pack(traces), x.targets(traces), strict=True)
        ]
        w = torch.tensor(x.INIT, dtype=x.DT, requires_grad=True)
        (grad,) = torch.autograd.grad(x.cost(data, prior, w), w)
        direction = torch.tensor(
            [[0.0, 1.0, 2.0, 3.0], [-3.0, -2.0, -1.0, 0.0]], dtype=x.DT
        )
        delta = 1e-5 * direction
        r = (
            x.cost(data, prior, w.detach() + delta)
            - x.cost(data, prior, w.detach() - delta)
        ) / 2e-5
        self.assertAlmostEqual(float(r), float((grad * direction).sum()), places=6)

    def test_rollout(self):
        seed = 268366001
        params = x.fit(seed)
        self.assertTrue(np.all(params[2][1][:, 1:] == 0))
        row = x.trial(seed, 5, params, "steady")
        self.assertEqual(row["scores"]["memory"], row["scores"]["separate"])
        self.assertIn("likelihood", row["scores"])
