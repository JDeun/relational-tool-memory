import unittest

import rtm_repair_memodaydory_riversnowkite as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(410366001, 410366002))
        self.assertEqual(z["method"], "evidence")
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
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_weights(self):
        q = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
        m = torch.tensor([[[0.75, 0.25], [0.25, 0.75]]], dtype=q.dtype)
        rule = own.Policy()
        r = rule.trust(q, q.flip(1), m)
        torch.testing.assert_close(r, torch.full_like(r, 0.7))
        torch.testing.assert_close(rule.trust(q, q, m), torch.full_like(r, 0.5))
        torch.testing.assert_close(rule.trust(q.flip(1), q, m), 1 - r)
