import unittest

import rtm_repair_memodaydory_amberfirskua as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(384566001, 384566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        logs = [[[4, [0.25, [1.0, 0.0, 0.0, 0.0]], [0.5, [0.0, 1.0, 0.0, 0.0]]]]]
        row = own.interpolate(logs, 0.2)[0][0][2]
        self.assertAlmostEqual(row[0], 1 / 3)
        self.assertTrue(
            torch.allclose(torch.tensor(row[1]), torch.tensor([0.5, 0.5, 0.0, 0.0]))
        )
        self.assertEqual(logs[0][0][2][0], 0.5)
        self.assertEqual(tuple(own.GRID), (0.1, 0.2, 0.4, 0.6))
