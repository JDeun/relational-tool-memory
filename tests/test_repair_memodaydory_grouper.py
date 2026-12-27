import unittest

import rtm_repair_memodaydory_grouper as g
import torch


class Transfer(unittest.TestCase):
    def test_overlap(self):
        with self.assertRaises(ValueError):
            g.audit([2302901, 2302903])
        self.assertEqual(len(g.audit([2302905])[0]), 3)
        roles = g.wire(4001001)
        self.assertEqual(sorted(g.ROLES[roles].sum(1).tolist()), [-1, 0, 1])

    def test_paired(self):
        r = torch.ones(2, 3, 5, dtype=torch.int8)
        z = g.Ledger(r, r)
        v = g.posterior(g.sufficient(z))
        self.assertAlmostEqual(float(v[0, 1] / v[0, 0]), 0.5 * (1 + 63 / 128) ** 2)
        self.assertAlmostEqual(float(v[0, 5] / v[0, 0]), 0.5 * (1 - 63 / 128) ** 2)
        self.assertTrue(torch.allclose(v.sum(1), torch.ones(3, dtype=g.DT)))

    def test_query(self):
        mu = torch.tensor([[0.25, -0.4, 0.7]], dtype=g.DT)
        self.assertTrue(torch.allclose(g.distribution(mu) @ g.CUBE, mu))
        self.assertEqual(
            g.answer(mu, torch.tensor([[1.0, 0.1, -0.3]], dtype=g.DT)).item(), 1
        )
        with self.assertRaises(ValueError):
            g.answer(mu, mu[:, None])

    def test_one_draw(self):
        z, x, b = g.draw(4001002, 7, torch.tensor([0, 7, 1]))
        v = g.estimate(g.ROLES[[0, 7, 1]], z)
        self.assertTrue((v.abs() < 1).all())
        self.assertTrue((v[:, 0].abs() == 0.25).all())
        self.assertEqual(list(g.predict(v, x).shape), [7, 2])
        self.assertEqual(list(b.shape), [7, 3])

    def test_discordance(self):
        u = torch.tensor([[1, 1], [1, -1], [-1, -1]])
        a = g.grade(u, u, torch.ones_like(u))
        self.assertEqual((a["fixed"], a["pair"], a["lost"]), (2, 3, 0))
