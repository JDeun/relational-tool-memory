import unittest

import rtm_repair_memodaydory_steerage as s
import torch


class SteerageTest(unittest.TestCase):
    def setUp(self):
        self.net = s.g.network(113)
        self.mem = s.g.memory(self.net, s.g.statistics(s.g.emission()))
        self.cal = torch.arange(24, dtype=s.g.DT).cos().view(6, 4)
        self.t = torch.arange(s.PARAMETERS, dtype=s.g.DT).sin() * 0.3

    def evaluate(self, key):
        return s.predict(self.net, self.mem, self.cal, self.t, key)

    def test_three_addresses(self):
        route = self.t.new_tensor([-1.0, 0.0, 1.0])
        addr = s.position(self.net, route)
        torch.testing.assert_close(addr, self.net.w["model.embed_tokens.weight"][7:10])

    def test_two_expansions(self):
        out = self.evaluate("matrix")
        for key in ("literal", "exact"):
            for a, b in zip(out, self.evaluate(key)):
                torch.testing.assert_close(a, b, atol=1e-10, rtol=0)

    def test_shift(self):
        base = self.evaluate("matrix")
        fixed = self.evaluate("center")
        self.assertTrue(base.first.equal(fixed.first))
        self.assertFalse(base.second.equal(fixed.second))
        self.assertFalse(self.evaluate("noFeedback").route.equal(base.route))
        self.assertTrue(fixed.route.equal(base.route))

    def test_gradient(self):
        self.t.requires_grad_()
        result = self.evaluate("matrix")
        result.second[:, 0].sum().backward()
        self.assertGreater(self.t.grad[64:72].abs().sum(), 0)
        self.assertGreater(self.t.grad[:24].abs().sum(), 0)

    def test_neutral_orientation(self):
        y = self.evaluate("matrix")._replace(hazard=torch.full((6,), 0.5, dtype=s.g.DT))
        x = s.g.emission()
        a = s.loss(y, x, x, x)
        b = s.loss(y, x, x.view(6, 3, 3).flip(-1).flatten(1), x)
        self.assertAlmostEqual(float(a), float(b))

    def test_independent(self):
        prior = self.mem.previous.state.clone()
        for key in s.TRAIN:
            result = self.evaluate(key)
            torch.testing.assert_close(result.mixture.sum(1), self.t.new_ones(6))
            self.assertTrue(((result.hazard >= 0) & (result.hazard <= 1)).all())
        self.assertTrue(self.mem.previous.state.equal(prior))
