import unittest

import rtm_repair_memodaydory_silverrocktern as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(416566001, 416566002))
        self.assertEqual(z["method"], "online")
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

            for j in range(t + 1, 20):
                values = z["log"]["book"][i][j]
                self.assertAlmostEqual(sum(values[7:]), 1.0)
                self.assertAlmostEqual(
                    z["log"]["dynamic"][i][j][10], 0.1 * (1 - values[7])
                )
            torch.testing.assert_close(
                row("updated")[: t + 3],
                row("fixed_bridge")[: t + 3],
                atol=1e-10,
                rtol=0.0,
            )

    def test_expert_weights(self):
        modes = torch.eye(10, dtype=torch.float64)[:6].expand(3, 6, 10)
        weights = modes.new_tensor(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.75, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        value = own.signal(weights, modes)
        torch.testing.assert_close(value[:, 10], weights.new_tensor([0.0, 0.1, 0.025]))
        torch.testing.assert_close(value[:, :10].sum(1), weights.new_ones(3))
        self.assertAlmostEqual(value[1, 1].item(), 1.0)
        self.assertAlmostEqual(value[2, 0].item(), 0.5)
