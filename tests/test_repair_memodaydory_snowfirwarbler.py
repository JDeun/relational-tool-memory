import unittest

import rtm_repair_memodaydory_snowfirwarbler as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(388166001, 388166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        values = torch.tensor([1.0 + 4.0e-13, 1.0, 2.0], dtype=torch.float64)
        self.assertEqual(own.first_minimum(values), 0)
        pair = torch.tensor(
            [[[[0.75, 0.5, 0.25, 0.0, 0.0], [0.35, 0.1, 0.25, 0.0, 0.0]]]],
            dtype=torch.float64,
        )
        self.assertTrue(
            torch.allclose(
                own.interpolate(pair, 0.625)[0, 0],
                pair.new_tensor([0.5, 0.5, 0.0, 0.0]),
            )
        )
        self.assertFalse(
            torch.allclose(
                own.interpolate(pair, 0.5),
                0.5 * (own.interpolate(pair, 1.0) + own.interpolate(pair, 0.0)),
            )
        )
