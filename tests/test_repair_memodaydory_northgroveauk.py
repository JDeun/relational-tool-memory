import unittest

import rtm_repair_memodaydory_northgroveauk as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(416366001, 416366002))
        self.assertEqual(z["method"], "gain")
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
            self.assertEqual(len(z["log"]["r"][i]), 12)
            torch.testing.assert_close(
                row("updated")[: t + 2], row("neutral")[: t + 2], atol=1e-10, rtol=0.0
            )
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_increment(self):
        table = torch.eye(10, dtype=torch.float64)[:6].unsqueeze(0)
        before = table.new_tensor([[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]])
        after = table.new_tensor([[0.0, 0.25, 0.5, 0.25, 0.0, 0.0]])
        policy = own.Policy()
        r = policy.trust(before, after, table)
        self.assertAlmostEqual(float(r[0, 10]), 0.075)
        self.assertAlmostEqual(float(r[0, 2]), 2.0 / 3.0)
        self.assertAlmostEqual(float(r[0, 3]), 1.0 / 3.0)
        r = policy.trust(after, after, table)
        self.assertEqual(float(r[0, 10]), 0.0)
        torch.testing.assert_close(r[0, :6], after[0])
