import unittest

import rtm_repair_memodaydory_dawnjuniperchat as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(390566001, 390566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        v = torch.tensor(own.MASS, dtype=torch.float64)[None, :]
        u = v.roll(1, -1)
        r = v.roll(2, -1)
        policy = own.Switch()
        for likelihood, expected in ((v, v), (u, u), (r, r), (torch.ones_like(v), r)):
            torch.testing.assert_close(policy.move(r, u, likelihood, 1.0), expected)
        torch.testing.assert_close(
            policy.move(r, u, v, 0.5, True), (r + v.flip(-1)) * 0.5
        )
