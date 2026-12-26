import unittest

import rtm_repair_memodaydory_robin as r
import torch


class Robin(unittest.TestCase):
    def test_copied(self):
        ans = torch.zeros(2, 4, dtype=r.DT)
        dist = torch.zeros(2, 3, 8, dtype=r.DT)
        dist[:, 0, 0] = 10
        mask = torch.tensor([True, False])
        self.assertEqual(r.choose(ans, dist, mask).tolist(), [0, 1])
        self.assertEqual(r.choose(ans, dist, mask, True).tolist(), [1, 1])

    def test_gradients(self):
        stack = r.a.t.make(1753299)
        h = torch.zeros(4, 6, dtype=r.DT)
        q = torch.ones(4, dtype=r.DT) * 0.25
        z = torch.tensor([[1, 0, 0]] * 4, dtype=r.DT)
        now = torch.full((4, 4), 0.25, dtype=r.DT)
        links = torch.full((4, 3, 8), 0.125, dtype=r.DT)
        for mode in r.MODES:
            params = [v.requires_grad_() for v in r.parameters(1753298)]
            args = (stack, params, mode, (h, q, z, now, links, now))
            left = r.loss(*args, exact=False)
            right = r.loss(*args, exact=True)
            g = torch.autograd.grad(left, params)
            other = torch.autograd.grad(right, params)
            torch.testing.assert_close((left, g), (right, other), atol=1e-8, rtol=0)

    def test_forget(self):
        p = r.parameters(1753296)
        z = torch.randn(2, 3, dtype=r.DT)
        q = torch.ones(2, dtype=r.DT) * 0.5
        x = torch.ones(2, 6, dtype=r.DT)
        self.assertTrue(
            torch.equal(
                r.update(p, x, z, q, 1, "forget")[0],
                r.update(p, -x, z, q, 1, "forget")[0],
            )
        )
