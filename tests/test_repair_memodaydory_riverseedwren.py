import unittest

import rtm_repair_memodaydory_riverseedwren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(398366001, 398366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_revise(self):
        p = own.Revision()
        p.weights = [torch.zeros((2, d, 5), dtype=torch.double) for d in (10, 5)]
        b = torch.arange(1, 7, dtype=torch.double).repeat(3, 1) / 21
        a = b.flip(1)
        choices = p.writes(b, a)
        torch.testing.assert_close(choices.sum(-1), torch.ones_like(choices[..., 0]))
        self.assertTrue(torch.equal(choices[:, 0], a))
        rates = p.rates(b, a)
        torch.testing.assert_close(
            (a[:, None, :] * rates).sum(2), torch.full_like(rates[:, :, 0], 0.1)
        )
        self.assertTrue((rates[:, 1, :3] == 0).all())
        self.assertTrue((p.rates(b, b)[:, :3] == 0.1).all())
        z = own.features([[3, 0, 1, 0.3]] * 3, b, a)
        self.assertTrue((p.choose(z) == 0).all())
        p.weights[0][0, 5, 1] = 1.0
        self.assertEqual(p.choose(z).tolist(), [[1, 0, 0, 0]] * 3)
