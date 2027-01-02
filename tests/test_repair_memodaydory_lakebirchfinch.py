import unittest

import rtm_repair_memodaydory_lakebirchfinch as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(410566001, 410566002))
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
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_order(self):
        p = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64).reshape(1, 3, 1, 1)
        q = p.new_tensor([0.1, 0.1, 0.3]).view_as(p)
        gate = own.Policy()

        def applied(r):
            return gate.remove(p, r, 0.4).flatten()

        torch.testing.assert_close(applied(q), p.new_tensor([0.16, 0.24, 0.0]))
        torch.testing.assert_close(applied(1 - q), p.new_tensor([0.0, 0.0, 0.4]))
        torch.testing.assert_close(applied(0 * q), 0.4 * p.flatten())
