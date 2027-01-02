import unittest

import rtm_repair_memodaydory_oakplainmartin as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(410166001, 410166002))
        self.assertEqual(z["method"], "normal")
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

    def test_mass(self):
        p = torch.tensor([[0.25, 0.5, 0.25]], dtype=torch.float64)
        r = torch.tensor([[0.0, 1.0, 0.0]], dtype=p.dtype)
        gate = own.Policy()
        d = gate.remove(p, r, 0.5)
        torch.testing.assert_close(
            d, torch.tensor([[0.1875, 0.125, 0.1875]], dtype=p.dtype)
        )
        torch.testing.assert_close(d + gate.remove(p, 1 - r, 0.5), p)
        self.assertAlmostEqual(float(d.sum()), 0.5)
