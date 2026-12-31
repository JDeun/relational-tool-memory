import unittest

import rtm_repair_memodaydory_sunnyreefskua as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(388366001, 388366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        w = torch.tensor(
            [[0.5, 0.25, 0.0625, 0.0625, 0.0625, 0.0625]], dtype=torch.float64
        )
        self.assertEqual(own.design(w).tolist(), [[1.0, 0.0, 0.0, 0.0]])
        fit = own.Robust()
        fit.solutions = w.new_zeros(3, 4, 17)
        fit.solutions[:, 0, 7] = w.new_tensor([0.4, 0.3, -0.1])
        self.assertEqual([v.item() for v in fit.options(w)], [0.0, 7 / 16])
        fit.solutions[2, 0, 7] = 0.1
        self.assertEqual(fit.rate(w).item(), 7 / 16)
