import unittest

import rtm_repair_memodaydory_sprucebaychat as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(412566001, 412566002))
        self.assertEqual(z["method"], "adaptive")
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
            self.assertEqual(len(z["log"]["r"][i]), 10)
            torch.testing.assert_close(
                row("updated")[: t + 2], row("neutral")[: t + 2], atol=1e-10, rtol=0.0
            )
            torch.testing.assert_close(
                row("updated")[: t + 3], row("quarter")[: t + 3], atol=1e-10, rtol=0.0
            )
            torch.testing.assert_close(
                torch.tensor(z["log"]["calibration"][i][t + 1][3:]),
                torch.tensor([0.125, 0.5, 0.375]),
            )
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_evidence(self):
        r = torch.arange(10, dtype=torch.float64).view(1, 10) / 9
        gate = own.Policy()
        torch.testing.assert_close(gate.preference(own.signal(r, 0.0)), r * 0.0)
        torch.testing.assert_close(
            gate.preference(own.signal(r, 0.25)),
            gate.preference(own.signal(1 - r, -0.25)),
        )
        prior = r.new_tensor([[0.125, 0.5, 0.375]])
        obs = r.new_tensor([[0.9, 0.5, 0.1]])
        updated = own.normalize(prior * obs)
        torch.testing.assert_close(updated, r.new_tensor([[0.28125, 0.625, 0.09375]]))
        self.assertLess(float(updated[0, 2] - updated[0, 0]), 0.0)
