import unittest

import rtm_repair_memodaydory_bluemagpie as t
import torch


class Tied(unittest.TestCase):
    def test_gradient(self):
        theta = torch.ones((3, 1, 4), requires_grad=True)
        full = t.expand(theta)
        self.assertEqual(full.shape, (48, 1, 4))
        full.sum().backward()
        self.assertEqual(theta.grad[:, 0, 0].tolist(), [24, 18, 6])

    def test_relation(self):
        g, _, net, head = t.r.init(42509999)
        t.n.tie(net)
        z = t.r.rand(g, 16, 8, 8)
        errors = t.reorder(
            net, head, {"x": z, "f": z[:, 0]}, torch.eye(8, dtype=z.dtype), head
        )
        self.assertLess(max(errors), 1.0e-10)
