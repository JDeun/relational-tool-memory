import unittest

import rtm_repair_memodaydory_angelfish as p
import torch


class Delayed(unittest.TestCase):
    def test_split(self):
        with self.assertRaises(ValueError):
            p.audit((2304901, 2304901))
        a = p.audit([2304801])[0]["environments"]
        self.assertEqual(sum("feedback" in row for row in a), 6)

    def test_training(self):
        w = p.weights(p.g.Ledger(torch.ones(3, 3, 5), torch.ones(3, 3, 5)))
        self.assertTrue((w > 0).all())
        self.assertTrue((w.sum(1) < 1).all())
        empty = p.g.Ledger(torch.ones(0, 3, 5), torch.ones(0, 3, 5))
        self.assertTrue(torch.allclose(p.weights(empty), torch.zeros_like(w)))

    def test_questions(self):
        sample = p.examples({"wire": 4002011, "past": 4002012, "test": 4002013}, 11)
        self.assertTrue(
            torch.allclose(sample.questions.norm(dim=-1), torch.ones(11, 2, dtype=p.DT))
        )
        self.assertTrue((sample.mu.abs() < 1).all())
        self.assertTrue((sample.y.abs() == 1).all())

    def test_two_steps(self):
        p.o.t.setup()
        s = p.o.t.make(4002014)
        u = p.examples({"wire": 4002015, "past": 4002016, "test": 4002017}, 5)
        theta = torch.linspace(-0.125, 0.08, 81, dtype=p.DT, requires_grad=True)
        pre = p.prep(s, u)
        for arm in ("carry", "refresh"):
            out = p.literal(s, theta, u.mu, u.questions, arm)
            r = p.projected(s, theta, u.mu, u.questions, pre, arm)
            self.assertTrue(torch.allclose(out, r, atol=1e-8))
            alt = u.questions.clone()
            alt[:, 1] *= -1
            new = p.literal(s, theta, u.mu, alt, arm)
            self.assertTrue(torch.equal(out[:, 0], new[:, 0]))
            grad = torch.autograd.grad(r.square().sum(), theta)[0]
            self.assertGreater(float(grad[:72].abs().sum()), 0)
