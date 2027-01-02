import unittest

import numpy as np
import rtm_repair_memodaydory_pineislepipit as c
import torch


class Grad(unittest.TestCase):
    @torch.enable_grad()
    def test_gradient(self):
        rng = np.random.default_rng(266566001)
        traces = [
            [
                ([None] * 6 + [int(rng.integers(2))], rng.uniform(0.1, 0.9, size=2))
                for _ in range(9)
            ]
            for _ in range(2)
        ]
        prior = rng.normal(size=16)
        data = c.pack(traces)
        coef = torch.tensor(c.INIT + rng.normal(size=(2, 4)) * 0.2, requires_grad=True)
        loss = c.cost(data, prior, coef)
        grad = torch.autograd.grad(loss, coef)[0]
        dx = torch.tensor(rng.normal(size=(2, 4)))
        numeric = (
            c.cost(data, prior, coef.detach() + dx * 1e-5)
            - c.cost(data, prior, coef.detach() - dx * 1e-5)
        ) / 2e-5
        self.assertAlmostEqual(float((grad * dx).sum()), float(numeric), places=7)
        rule = c.policy(coef.detach().numpy())
        check = sum(
            np.log(c.b.mode(st) @ ev)
            for trace in traces
            for st, (_, ev) in zip(c.b.run(trace, prior, rule=rule), trace, strict=True)
        )
        self.assertAlmostEqual(float(loss.detach()), -check / 2, places=10)

    def test_initial(self):
        np.testing.assert_allclose(
            c.policy(c.INIT)(c.b.start(np.zeros(16)), np.ones(2), []), [0.1, 0.1]
        )
