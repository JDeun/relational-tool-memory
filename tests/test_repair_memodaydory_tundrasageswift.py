import unittest

import rtm_repair_memodaydory_tundrasageswift as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(418566001, 418566002))
        self.assertEqual(z["method"], "residual")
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

    def test_memory(self):
        b = torch.tensor([[[0.1, 0.2], [0.3, 0.4]]], dtype=torch.float64)
        m = b.new_zeros((1, 10))
        m[:, :2] = 0.5
        r = b.new_zeros((1, 2, 10))
        r[:, :, 0] = 0.25
        r[:, :, 1] = -0.25
        f = b.new_tensor([[[0.2, 0.2], [0.2, 0.8]]])
        sign = b.new_ones((1, 1, 1))
        x = own.pair461(b, f, m, r, sign)
        y = own.pair461(b, f, m, r, -sign)
        own.close((x + y) / 2, m[:, None, :, None].expand_as(x))
        own.close(x[:, 1], m[:, :, None].expand_as(x[:, 1]))
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(x[0, 0, 0, 1]), 0.25)
