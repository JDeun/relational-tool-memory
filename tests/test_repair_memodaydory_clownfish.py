import unittest

import rtm_repair_memodaydory_clownfish as c
import torch


class Vote(unittest.TestCase):
    def test_joint(self):
        old, new = c.generate(c.f.rng(4210001), 16, True)
        self.assertTrue(torch.equal(old[:, 2], new[:, 2]))
        self.assertTrue(torch.equal(old[:, 0] == new[:, 0], old[:, 1] == new[:, 1]))

    def test_prediction(self):
        stack = c.o.t.make(4210002)
        g = c.f.rng(4210003)
        n = 7
        x = c.f.rand(g, n, 8)
        _, taps, _ = c.f.ticket(stack, c.f.prefix(stack, n), x, x * 0)
        b = c.l.prior(x[:, :3], torch.full((9,), 1 / 9, dtype=c.D))
        for k in c.t.SITES:
            row, err = c.decision(taps[k + "_0"], b, x[:, 3:6])
            self.assertTrue(torch.equal(row["adaptive"], row["direct"]))
            self.assertLess(err, 1e-9)

    def test_miniature(self):
        report = c.evaluate(c.l.plan(4210011, 1)[0], False, 16, 20, 32, 10, (1, 3))
        self.assertEqual(report["results"]["4"]["arms"]["direct"]["different"], 0)
        self.assertAlmostEqual(sum(report["prior"]), 1.0)
