import unittest

import rtm_repair_memocenter_run as r
import torch
from test_repair_memocenter_layer import Curve, example


class InterventionTest(unittest.TestCase):
    def test_fixed_observations(self):
        rec, net, _ = example(8)
        torch.nn.init.normal_(net.gate.weight, std=0.05)
        models = [net] * 4
        a, b, c, d = torch.randn(4, 8, 16)
        q = torch.randn(8, 2, 16)

        def run(a, b, c, d):
            return r.answers(Curve(), rec, models, net, (a, b, q, c), d, torch.ones(2))

        v, s, z, t = run(a, b, c, d)
        alt = run(c, d, a, b)[0]
        self.assertEqual(v.shape, (7, 7, 8, 2))
        self.assertEqual(s.shape, (7, 4, 8, 2))
        self.assertEqual(z.shape, (7, 8, 4))
        self.assertFalse(t.any())
        self.assertTrue(torch.equal(v[0], v[3]))
        self.assertTrue(torch.equal(v[0], alt[5]))
        self.assertTrue(torch.equal(v[1], alt[4]))
        self.assertTrue(torch.equal(v[4], alt[1]))
        self.assertTrue(torch.equal(v[2], run(c, b, a, d)[0][2]))
        self.assertTrue(torch.equal(v[6], run(a, d, c, b)[0][6]))

    def test_frozen(self):
        _, net, _ = example()
        d = {"testPhi": torch.zeros(16), "oldPhi": torch.zeros(10)}
        for k, v in net.state_dict().items():
            d["tiny_feedback_" + k.replace(".", "_")] = v.numpy()
        n = r.restore(d, "tiny", "cpu")
        self.assertTrue(torch.equal(n.direction, net.direction))
        self.assertFalse(n.training)

    def test_priority(self):
        rec, net, _ = example(8)
        models = [net] * 4
        a, b, c, d = torch.randn(4, 8, 16)
        q = torch.randn(8, 2, 16)
        y = r.priorities(Curve(), rec, models, net, (a, b, q, c), d, torch.ones(2))
        self.assertEqual(y.shape, (2, 2, 7, 8, 2))
        x = r.priorities(Curve(), rec, models, net, (b, a, q, d), c, torch.ones(2))
        torch.testing.assert_close(y[:, 0], x[:, 0].flip(0))
