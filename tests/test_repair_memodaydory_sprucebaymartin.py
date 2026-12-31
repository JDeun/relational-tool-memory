import unittest

import rtm_repair_memodaydory_sprucebaymartin as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(382366001, 382366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Channel()
        p.cut = [0.2, 0.3, 0.1]
        z = torch.tensor([0.8, 0.1, 0.1, 0.2, 0.1], dtype=torch.float64)
        d = z.new_tensor([0.1, 0.2, 0.4, 0.5, 0.3])
        h = z.new_tensor([0.6, 0.1, 0.7, 0.2, 0.5])
        first, boost = p.signals(z, d, h)
        self.assertEqual(first.tolist(), [True, False, False, False, True])
        self.assertEqual(boost.tolist(), [False, False, True, False, False])
