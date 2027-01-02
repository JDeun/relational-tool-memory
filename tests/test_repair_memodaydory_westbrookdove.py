import unittest

import rtm_repair_memodaydory_westbrookdove as m
import torch


class TestTransfer(unittest.TestCase):
    def test_study(self):
        z = m.study(range(442566001, 442566002))
        self.assertEqual(z["switch"]["method"], "transfer")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i in range(8):
            self.assertEqual(p["switch"][i][:2], p["frozen_c473"][i][:2])
            for k, n in (
                ("switch_check", 20),
                ("repair_switch", 0 if z["damage"][i] else 20),
                ("conditional473", 2),
            ):
                torch.testing.assert_close(
                    torch.tensor(p["switch"][i][:n], dtype=torch.float64),
                    torch.tensor(p[k][i][:n], dtype=torch.float64),
                    rtol=0.0,
                    atol=1.0e-10,
                )

    def test_evidence(self):
        src = torch.arange(1, 81, dtype=torch.float64).reshape(2, 2, 10, 2)
        x = src / src.flatten(1).sum(1)[:, None, None, None]
        rates = x.new_tensor([[0.07, 0.1, 0.5], [0.03, 0.28, 0.38]])
        ab = torch.linspace(0.005, 0.46, 36, dtype=x.dtype).reshape(2, 2, 9)
        obs = 1 + x
        obs[0] = 0.7
        logits = (
            torch.linspace(-3, 3, 20, dtype=x.dtype).reshape(2, 10).requires_grad_()
        )
        p = logits.sigmoid()
        a = m.fast473(x, ab, ab.flip(-1), rates, p, obs)
        b = m.dense_c473(x, ab, ab.flip(-1), rates, p, obs)
        for left, right in zip(a, b, strict=True):
            torch.testing.assert_close(left, right, rtol=0.0, atol=1.0e-13)
        z = (b[0] * obs).flatten(1).sum(1)
        expected = torch.autograd.grad(z.log().sum(), logits)[0]
        actual = p * (1 - p) * (a[3] - a[4]) / z[:, None]
        torch.testing.assert_close(expected, actual, rtol=0.0, atol=1.0e-13)
        self.assertLess(float(expected[0].abs().max()), 1.0e-13)
        self.assertGreater(float(expected[1].abs().max()), 1.0e-10)
