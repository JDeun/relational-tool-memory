import unittest

import rtm_repair_memodaydory_baywoodwarbler as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(380366001, 380366002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        p = torch.tensor(
            [[0.5, 0.1, 0.1, 0.1, 0.1, 0.1], [0.25, 0.15, 0.15, 0.15, 0.15, 0.15]],
            dtype=torch.float64,
        )
        u = own.Group().select(p, p)
        self.assertEqual(u[:, 0].tolist(), [1.0, 0.0])
        self.assertTrue(torch.allclose(u[1, 1:], torch.full_like(u[1, 1:], 0.2)))
        v = own.Group(reverse=True).select(p, p)
        self.assertEqual(v[:, 0].tolist(), [0.0, 1.0])
