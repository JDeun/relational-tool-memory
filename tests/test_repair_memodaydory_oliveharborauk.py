import unittest

import rtm_repair_memodaydory_oliveharborauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(400166001, 400166002))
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
        pooled = f.correct(z.mean(0, keepdim=True), torch.ones(1, dtype=torch.long))
        first = f.correct(z, torch.ones(6, dtype=torch.long)).mean(0, keepdim=True)
        self.assertAlmostEqual(float(pooled[0, 0, 2, 0]), 121 / 219)
        self.assertAlmostEqual(float(first[0, 0, 2, 0]), 121 / 291)
        f.weights = [torch.zeros((5, d, 5), dtype=torch.double) for d in (12, 5)]
        x = torch.ones((2, 12), dtype=torch.double)
        self.assertTrue((f.choose(x) == 0).all())
        f.weights[0][0, 10, 2] = 1.0
        self.assertEqual(f.choose(x).tolist(), [[2] + [0] * 9] * 2)
