import unittest

import rtm_repair_memodaydory_birchgladewarbler as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(392166001, 392166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        f = own.Fixed()
        labels = torch.zeros((8, 20), dtype=torch.long)
        v = torch.full((8, 20, 20, 4), 0.25, dtype=torch.float64)
        self.assertEqual(f.fit(None, v, labels)["index"], 0)
        v[:, 4, :, 0] = 1.0
        v[:, 4, :, 1:] = 0.0
        self.assertEqual(f.fit(None, v, labels)["index"], 4)
        self.assertEqual(int(f.predict((labels,))[0]), 4)
