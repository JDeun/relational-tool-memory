import unittest

import rtm_repair_memodaydory_forepeak as p
import rtm_repair_memodaydory_trunnion as t
import torch


class ForepeakTest(unittest.TestCase):
    def test_empty(self):
        h = p.estimate(torch.zeros(2, 0))
        torch.testing.assert_close(h, torch.tensor([0.5, 0.5], dtype=p.g.DT))

    def test_count(self):
        h = p.estimate(torch.tensor([[0, 1], [1, 0], [0, 0], [1, 1]]))
        torch.testing.assert_close(h[:2], h.new_tensor([0.5, 0.5]))
        self.assertAlmostEqual(float(h[2] + h[3]), 1)
        self.assertLess(h[2], 0.5)

    def test_equivalence(self):
        w = torch.stack([p.GRID.new_tensor([0.5, 0, 0, 0, 0.5, 0])] * 5)
        for k in p.f.KINDS:
            plans = p.policy(w, p.GRID, k)
            for i, h in enumerate(p.GRID.tolist()):
                a = t.plan(w[i : i + 1], k, h)
                for v, u in zip(plans, a):
                    self.assertTrue(v[i].equal(u[0]))

    def test_draw(self):
        h, e = p.generate(1, 5)
        self.assertEqual(e.shape, (5, 64))
        self.assertTrue(torch.isin(h, p.GRID).all())
