import unittest

import rtm_repair_memodaydory_ambercrestskua as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(386566001, 386566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Horizon()
        p.two = [0.1, -0.2, 1.0, 0.0, 0.0]
        z = torch.tensor([0.1, 0.9, 0.1, 0.9, 0.9], dtype=torch.float64)
        fresh = torch.tensor([True, True, False, False, False])
        used = torch.tensor([False, True, False, False, True])
        prefer = torch.tensor([True, False, True, False, True])
        self.assertEqual(
            p.choose(fresh, used, prefer, z, z, z).tolist(),
            [False, True, True, False, False],
        )
