import unittest

import rtm_repair_memodaydory_alderfernshrike as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(392366001, 392366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        groups = own.Groups().options()
        self.assertEqual(len(set(groups)), 20)
        x = torch.arange(18, dtype=torch.float64).view(1, 9, 2)
        for g in groups:
            z = own.collect(x, torch.tensor(g), 2)
            self.assertTrue(torch.equal(z.sum(1), x.sum(1)))
            self.assertEqual(tuple(sorted(set(g))), (0, 1))
