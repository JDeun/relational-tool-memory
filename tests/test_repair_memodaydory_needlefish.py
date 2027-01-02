import unittest

import rtm_repair_memodaydory_needlefish as n
import torch


class Posterior(unittest.TestCase):
    def test_null(self):
        state = n.init(2)
        one = torch.ones(2, dtype=n.D)
        x = torch.zeros(2, 3, dtype=n.D)
        self.assertTrue(n.equal(state, n.observe(state, x, one)))

    def test_axis(self):
        observed = torch.tensor([[2.0, 0, 0]], dtype=n.D)
        s = n.observe(n.init(1), observed, torch.tensor([5.0], dtype=n.D), 1.0)
        mu, p = n.decode(s)
        self.assertAlmostEqual(float(mu[0, 0]), 2)
        self.assertAlmostEqual(float(p[0, 0, 0]), 0.2)

    def test_history(self):
        w = n.rand(n.rng(4201001), 6, 3)
        record = n.history(4201002, w)
        _, (m, p), e = n.scan(record)
        self.assertLess(e, 1e-10)
        self.assertLess(float((m @ n.AXIS).abs().max()), 1e-11)
        self.assertTrue(torch.allclose(p @ n.AXIS, n.AXIS.expand_as(m)))

    def test_all_sites(self):
        stack = n.o.t.make(4201003)
        g = n.rng(4201004)
        x = n.rand(g, 12, 8)
        saved, taps, features = n.ticket(stack, n.prefix(stack, len(x)), x, x * 0)
        col = n.rand(g, 12, 3)
        for key in n.HEADS:
            self.assertTrue(
                torch.equal(
                    n.sign(n.emit(taps[key], col)), n.sign(n.dot(features[key], col))
                )
            )
        n.check(saved, n.plain(stack, n.prefix(stack, len(x)), x))

    def test_small(self):
        row = n.study(n.plan(4201011, 1)[0], 10, 24, 8)
        self.assertEqual(row["arms"]["direct"]["diff"], 0)
        self.assertAlmostEqual(row["direction_variance"][1], 0.2)
        self.assertEqual(row["verified"], 10)
