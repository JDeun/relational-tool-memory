import unittest

import rtm_repair_memodaydory_cedarcoastibis as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(398166001, 398166002))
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
        self.assertTrue(
            (choices[:, 2, :2] == 0).all() and (choices[:, 3, 2:] == 0).all()
        )
        z = own.features([[3, 0, 1, 0.3]] * 3, b, a)
        self.assertTrue((p.choose(z) == 0).all())
        p.weights[0][0, 5, 1] = 1.0
        self.assertEqual(p.choose(z).tolist(), [[1, 0, 0, 0]] * 3)
