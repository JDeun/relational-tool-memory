import unittest

import rtm_repair_memodaydory_ridgeashkite as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(414566001, 414566002))
        self.assertEqual(z["method"], "sharp")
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
                row("updated")[: t + 3],
                row("initial_strength")[: t + 3],
                atol=1e-10,
                rtol=0.0,
            )
            torch.testing.assert_close(
                torch.tensor(z["log"]["calibration"][i][t + 1][3:]),
                torch.tensor([4 / 17, 8 / 17, 5 / 17]),
            )
            for name in (
                "uniform_output",
                "uniform_signal",
                "weak_signal",
                "fast_signal",
            ):
                torch.testing.assert_close(
                    row("updated")[: t + 3], row(name)[: t + 3], atol=1e-10, rtol=0.0
                )
            self.assertEqual(z["log"]["power"], own.Policy.power)
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_evidence(self):
        gate = own.Policy()
        p = torch.tensor([gate.weights], dtype=torch.float64)
        z = p.new_tensor([[0.9, 0.5, 0.1]])
        q = gate.update(p, z, gate.power)
        reference = p * z**gate.power
        torch.testing.assert_close(q, reference / reference.sum(1, keepdim=True))
        self.assertLess(float(q[0, 2] - q[0, 0]), 0.0)
        torch.testing.assert_close(
            q, gate.update(p.flip(1), z.flip(1), gate.power).flip(1)
        )
        torch.testing.assert_close(p, gate.update(p, z * 0 + 0.3, gate.power))
        torch.testing.assert_close(q, gate.update(p, z * 1.0e-60, gate.power))
