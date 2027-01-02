import unittest

import rtm_repair_memodaydory_birchmistloon as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(418166001, 418166002))
        self.assertEqual(z["method"], "centered")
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

    def test_marginals(self):
        b = torch.arange(36, dtype=torch.float64).reshape(1, 9, 2, 2)
        b = b / b.sum()
        f = torch.arange(18, dtype=b.dtype).reshape(1, 9, 2) / 20
        m = torch.arange(10, dtype=b.dtype)[None, :] / 45
        a = own.matched_target(b, f, m, m, 1.0)
        opposite = own.matched_target(b, f, m, m, -1.0)
        own.close((a + opposite) / 2, m[:, None, :, None].expand_as(a))
        self.assertGreater(float((a - opposite).abs().max()), 1.0e-6)
        for x in (a, opposite):
            own.close((b.sum(1).unsqueeze(2) * x).sum((1, 3)), m)
