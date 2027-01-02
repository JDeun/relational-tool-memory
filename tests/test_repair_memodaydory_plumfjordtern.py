import unittest

import rtm_repair_memodaydory_plumfjordtern as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(400366001, 400366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertTrue(all(len(v) == 12 for v in z["update"]["memory"]["x"]))

    def test_switch(self):
        f = own.Revision()
        z = (
            torch.tensor([[13, 1, 11], [1, 13, 11]] * 3, dtype=torch.double)[
                :, None, :, None
            ]
            / 25
        )
        mu = z.mean(0, keepdim=True)
        alpha = z.new_full((1, 6, 1, 1), 1 / 6)
        v = f.context(alpha, z[None], mu)
        torch.testing.assert_close(v.flatten(), z.new_tensor([36 / 625, 36 / 625, 0]))
        k = torch.ones(1, dtype=torch.long)
        t = f.correct(mu, k, v)
        self.assertGreater(float(t[0, 0, 2, 0]), float(mu[0, 0, 2, 0]))
        torch.testing.assert_close(f.correct(mu, k * 3, v), mu)
        torch.testing.assert_close(f.power(mu, k, v) + f.power(mu, k * 2, v), 1.1 * mu)
        torch.testing.assert_close(f.correct(mu, k * 4, v), mu)
        f.weights = [torch.zeros((5, d, 5), dtype=torch.double) for d in (12, 5)]
        x = torch.ones((2, 12), dtype=torch.double)
        self.assertTrue((f.choose(x) == 0).all())
        f.weights[0][0, 10, 2] = 1.0
        self.assertEqual(f.choose(x).tolist(), [[2] + [0] * 9] * 2)
