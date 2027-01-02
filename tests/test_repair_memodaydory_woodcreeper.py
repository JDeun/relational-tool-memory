"""Hand checks for calibration and the causal prefix. No evaluation episodes."""

import unittest

import rtm_repair_memodaydory_woodcreeper as c
import torch


class Checks(unittest.TestCase):
    def setUp(self):
        self.axes = c.t.geometry(7101091, 35)
        self.frame = c.t.Basis(self.axes, c.t.normalize(self.axes.sum(0)))
        self.data, _, _ = c.t.world(7101092, 12, self.axes)
        p = torch.ones(32, 4, 2, dtype=c.g.D) / 2
        p[:, 0, 0] = 1
        p[:, 0, 1] = 0
        self.table = (p, torch.full_like(p, 0.5))

    def test_prior(self):
        self.assertEqual(c.PRIOR.sum(), 1)
        self.assertEqual(c.PRIOR[c.K < 0].sum(), 0.25)
        self.assertTrue(torch.equal(c.LIKE[:, 1] + c.LIKE[:, 2], c.LIKE[:, 0]))
        # Independent K means even perfect calibration cannot improve an answer.
        plan = c.decision(self.data, self.frame, self.table, c.PRIOR)
        self.assertLess(plan.gain.abs().max(), 1e-12)
        self.assertLess(plan.identify.abs().max(), 1e-12)

    def test_hidden_inversion(self):
        # Two equally likely worlds. Both CE and EK are positive. Changing the
        # actuator changes which command should be followed.
        prior = torch.zeros_like(c.PRIOR)
        prior[0] = prior[7] = 0.5
        # Equal projections make command likelihood independent of O.
        vector = self.frame.shared / (self.frame.shared @ self.axes[1])
        x = torch.stack((vector, -vector))[None]
        data = c.w.a.Inputs(x, self.data.history[:1])
        plan = c.decision(data, self.frame, self.table, prior)
        self.assertAlmostEqual(plan.identify.item(), 0.375)
        z = torch.tanh(torch.tensor(1.25, dtype=c.g.D)).item()
        self.assertAlmostEqual(plan.gain.item(), z * 0.5 * 0.75 / 2)
        self.assertLess(c.check(plan, self.frame, self.table, data, prior), 1e-12)

    def test_hidden_before_purchase(self):
        ask = c.Receipt(torch.tensor([1, 2, 1, 2]))
        self.assertEqual(
            ask(torch.tensor([True, False, False, True])).tolist(), [1, 0, 0, 2]
        )
        with self.assertRaises(AssertionError):
            ask(torch.tensor([0, 1, 2, 1]))

    def test_selective_projection(self):
        plan = c.decision(self.data, self.frame, self.table, c.PRIOR)
        net = c.g.Dory(*c.g.fixture(7101093, 1, 2)[:2], c.g.recurrent)
        left = c.prefix(net, self.frame, self.data, plan)
        right = c.prefix(net, self.frame, self.data, plan, c.g.expansion)
        torch.testing.assert_close(left.gate, right.gate)
        reply = torch.arange(12) % 3
        values = c.read(plan, reply)
        h, z = c.update(net, self.frame, left, values, reply != 0, "write")
        self.assertEqual(len(z), 8)
        expected = 2 * values.score + values.source
        torch.testing.assert_close(h @ self.frame.shared, expected[reply != 0])
        for key in c.VARIANTS:
            _, empty = c.update(net, self.frame, left, values, reply < 0, key)
            self.assertEqual(len(empty), 0)
