import unittest

import rtm_repair_memodaydory_citrusbaytern as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(360166001, 360166002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        l = torch.zeros((1, 2, 2, 2, 2), dtype=torch.float64)
        r = torch.zeros((1, 2, 2, 2, 2), dtype=l.dtype)
        l[0, 0, 0, 0, 0] = l[0, 1, 1, 0, 0] = 1.0
        r[:, 0, :, 0, :] = 1.0
        r[:, 1, :, 1, :] = 1.0
        d = {"left": l, "right": r}
        for w, expected in ((0.0, 0.0), (0.5, 0.5), (1.0, 0.0), (0.8, 0.32)):
            errors = []
            p = l.new_tensor([w])
            self.assertAlmostEqual(own.tv_test(d, p, errors).item(), expected)
            self.assertLess(max(errors), 1.0e-10)
            slow = own.join_mass(d, p, True)
            fast = own.join_mass(d, p)
            self.assertTrue(
                all(torch.allclose(a, b) for a, b in zip(fast, slow, strict=True))
            )
