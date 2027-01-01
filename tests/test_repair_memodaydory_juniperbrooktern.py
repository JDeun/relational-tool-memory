import unittest

import rtm_repair_memodaydory_juniperbrooktern as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(424166001, 424166002))
        self.assertEqual(z["method"], "live_quantile")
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
            self.assertEqual(len(z["log"]["r"][i]), 32)
            torch.testing.assert_close(
                row("updated")[: t + 2], row("neutral")[: t + 2], atol=1e-10, rtol=0.0
            )
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

            self.assertTrue(
                all(k == [1.0, 4.0] for k in z["log"]["timing"][i][t + 1 :])
            )
            torch.testing.assert_close(
                row("updated")[: t + 3], row("output_d")[: t + 3], atol=1e-10, rtol=0.0
            )
            if i // 2 % 2:
                torch.testing.assert_close(
                    row("updated"), row("neutral"), atol=1e-10, rtol=0.0
                )

    def test_live_table(self):
        m = torch.zeros((1, 2, 10, 2), dtype=torch.float64)
        m[:, :, :2] = m.new_tensor([[0.08, 0.04], [0.12, 0.26]])
        b = m.sum(2)
        h = m.new_zeros((1, 2, 10))
        h[:, :, 0] = 1.0
        sign = m.new_ones((1, 1, 1))
        forward = own.Policy.post(b, m, h, sign)
        reverse = own.Policy.post(b, m, h, -sign)
        tied = own.Policy.post(b, m, torch.zeros_like(h), sign)
        for q in (forward, reverse, tied):
            a = q * b[:, :, None, :]
            own.close(a.sum(2), b)
            own.close(a.sum(3), m.sum(3))
        self.assertAlmostEqual(float(forward[0, 0, 0, 0]), 0.6)
        self.assertAlmostEqual(float(reverse[0, 0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(tied[0, 0, 0, 0]), 0.24)
        self.assertAlmostEqual(float(forward[0, 0, 0, 1]), 0.0)
