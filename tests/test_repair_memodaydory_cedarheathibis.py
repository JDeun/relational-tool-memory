import unittest

import rtm_repair_memodaydory_cedarheathibis as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(418366001, 418366002))
        self.assertEqual(z["method"], "ordered")
        self.assertEqual(len(z["gold"]), 8)
        p = z["predictions"]
        for i, c in enumerate(z["checks"]):
            t = c[0]
            self.assertEqual(len(z["log"]["ledger"][i]), 19 - t)
            self.assertEqual(len(z["paths"][i]), t - 1)

            def row(name, i=i):
                return torch.tensor(p[name][i], dtype=torch.float64)

            torch.testing.assert_close(
                row("updated"), row("updated_external"), atol=1e-10, rtol=0.0
            )
            torch.testing.assert_close(
                row("updated")[: t + 3],
                row("output_gate")[: t + 3],
                atol=1e-10,
                rtol=0.0,
            )
            self.assertEqual(len(z["log"]["r"][i]), 52)
            torch.testing.assert_close(
                row("updated")[: t + 2], row("neutral")[: t + 2], atol=1e-10, rtol=0.0
            )
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_ties(self):
        b = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float64)
        scores = b.new_tensor([[0.2, 0.2, 0.6, 0.8]])
        m = b.new_zeros((1, 10))
        m[0, :3] = b.new_tensor([0.25, 0.25, 0.5])
        r = m.clone()
        plus = own.order461(b, scores, m, r, b.new_ones((1, 1, 1)))
        minus = own.order461(b, scores, m, r, -b.new_ones((1, 1, 1)))
        own.close(plus[0, 0], plus[0, 1])
        self.assertAlmostEqual(float(plus[0, 0, 0]), 0.5)
        self.assertAlmostEqual(float(plus[0, 2, 2]), 1.0)
        self.assertAlmostEqual(float(minus[0, 0, 2]), 1.0)
        own.close(minus.mean(1), m)
