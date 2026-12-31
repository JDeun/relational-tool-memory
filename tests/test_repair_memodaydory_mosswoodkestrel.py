import unittest

import rtm_repair_memodaydory_mosswoodkestrel as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(380566001, 380566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        def q(v):
            return torch.tensor(
                [[r, *([(1 - r) / 5] * 5)] for r in v], dtype=torch.float64
            )

        u = q([0.8, 0.8, 0.55, 0.8, 0.2, 0.3, 0.8])
        v = q([0.9, 0.6, 0.45, 0.2, 0.8, 0.45, 0.8])
        ans = q([0.9, 0.55, 0.5, 1 / 17, 16 / 17, 0.475, 0.8])
        self.assertTrue(torch.allclose(own.Conflict().select(u, v), ans))
        self.assertTrue(torch.equal(own.Conflict(early=True).select(u, v), u))
        self.assertTrue(
            torch.allclose(own.Conflict(reverse=True).select(u, v)[:, 0], 1 - ans[:, 0])
        )
