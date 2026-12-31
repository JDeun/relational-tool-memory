import unittest

import rtm_repair_memodaydory_clearheathkite as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(366366001, 366366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        v = torch.arange(1, 37, dtype=torch.float64).reshape(1, 9, 2, 2)
        key = own.mask(torch.tensor([3])[:, None, None].expand(-1, 2, 2))
        mass = own.group(v, key)
        torch.testing.assert_close(mass[:, 0], v[:, 3])
        torch.testing.assert_close(mass.sum(1), v.sum(1))
