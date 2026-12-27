import itertools
import unittest

import rtm_repair_memodaydory_snowcap as m
import torch


class CapTests(unittest.TestCase):
    def setUp(self):
        self.p = m.Params(torch.eye(8, dtype=m.D)[0], m.Law())
        self.d, self.ask, self.t = m.trial(26991001, 5, self.p.axis)

    def test_states(self):
        pri, v = m.nuisance(m.Law())
        self.assertAlmostEqual(float(pri.sum()), 1.0)
        torch.testing.assert_close((v[:, :, 0] * pri).sum(1), m.C * (9 / 16) * (3 / 16))
        tab = m.table(m.Law())
        for w, z in itertools.pairwise(tab):
            torch.testing.assert_close(z.sum(-2), w.unsqueeze(-2).expand_as(z.sum(-2)))

    def test_integral(self):
        n = m.collect(self.ask, torch.full((len(self.d.o), 3), -1, dtype=torch.long))
        comp = m.components(self.d, self.p)
        pr, weights, _ = m.verify(self.d, self.p, n, comp)
        self.assertEqual(pr.numel(), 10)
        r = m.route(self.d, self.p.law)
        independent = m.q.direct(self.d.x, r, self.p.axis, 0.0)
        torch.testing.assert_close(
            m.controls(self.d, self.p, weights, n, comp)["zero"], independent
        )

    def test_plan(self):
        rec, _, skip = m.acquire(self.d, self.ask, self.p, 1.0)
        self.assertEqual(skip, len(self.d.x))
        self.assertTrue((rec.actions == -1).all())
        self.assertTrue((rec.received == 0).all())
        a = m.evaluation(self.d, self.ask, self.t, self.p, self.p, 1 / 256)
        self.assertEqual(
            a["score"]["all"],
            {k: v for k, v in a["score"]["known"].items() if k != "best"},
        )
        agg = m.summary([a, a])
        self.assertEqual(agg["n"], 20)

    def test_fit(self):
        plain = m.q.plain(26991002, 40, self.p.axis)
        p = m.parameters(plain, self.d, self.ask)
        self.assertAlmostEqual(sum(p.law.c), 1.0)
        self.assertAlmostEqual(float(p.axis.norm()), 1.0)
