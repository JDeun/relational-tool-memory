import unittest

import rtm_repair_memodaydory_morningtidewren as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(382566001, 382566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = own.Forecast()
        cut = p.fit(
            [
                [
                    [4, 0.25, 0.25, 0.0],
                    [5, 0.25, 0.25, 0.0],
                    [6, 0.25, 0.25, 1.0],
                    [7, 0.25, 0.25, 1.0],
                    [8, 0.25, 0.25, 1.0],
                ]
            ]
        )
        self.assertAlmostEqual(cut[3], 0.5)
        self.assertAlmostEqual(cut[4], 1 / 3)
        self.assertAlmostEqual(cut[7], 1 / 3)
        self.assertAlmostEqual(cut[-1], 0.5)
        h = torch.tensor([0.5, 1.0, 0.0], dtype=torch.float64)
        first, boost = p.signals(h, 1.0 - h, h)
        self.assertEqual(first.tolist(), [False, True, False])
        self.assertEqual(boost.tolist(), [False, False, True])
