import unittest

import rtm_repair_memodaydory_tealhavenlark as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(366166001, 366166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        import numpy as np

        w = np.array([0.5, 0.25, 0.0625, 0.0625, 0.0625, 0.0625])
        p = np.zeros((6, 2, 10, 2))
        p[:, 0, 0, 0] = 1
        self.assertEqual(
            own.top(torch.from_numpy(own.grouping(w, p)[2])[None]).item(), 0
        )
        for split in range(31):
            mask = (np.arange(6) != 0) & (((split << 1) >> np.arange(6)) % 2 == 0)
            p *= 0
            p[mask, 0, 0, 0] = 1
            p[~mask, 1, 1, 0] = 1
            _, _, values, _, risk = own.grouping(w, p)
            self.assertEqual(own.top(torch.from_numpy(values)[None]).item(), split)
            self.assertEqual(risk[0], 0.0)
