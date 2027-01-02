import unittest

import rtm_repair_memodaydory_silverforestauk as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(366566001, 366566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        u = (
            torch.arange(1, 145, dtype=torch.float64)
            .reshape(1, 9, 2, 2, 4)
            .sin()
            .add(1.1)
        )
        v = (
            torch.arange(1, 161, dtype=torch.float64)
            .reshape(1, 2, 2, 4, 10)
            .cos()
            .softmax(-1)
        )
        joint = torch.einsum("bcsmk,bsmkw->bcswm", u, v)
        for left, right in zip(
            own.small_score(u, v), own.full_score(joint), strict=True
        ):
            torch.testing.assert_close(left, right, atol=1.0e-12, rtol=0)
        torch.testing.assert_close(
            own.small_score(u * 0, v)[0], torch.zeros(1, 2, 2, 9, dtype=u.dtype)
        )
