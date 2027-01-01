import unittest

import rtm_repair_memodaydory_maplehillibis as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(424566001, 424566002))
        self.assertEqual(z["method"], "lagged")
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

            self.assertEqual(z["log"]["timing"][i][t + 1], [0.0, 0.0])
            torch.testing.assert_close(
                row("recent")[: t + 4], row("updated")[: t + 4], atol=1e-10, rtol=0.0
            )
            torch.testing.assert_close(row("once"), row("common"), atol=1e-10, rtol=0.0)
            torch.testing.assert_close(
                row("updated")[: t + 3], row("output_d")[: t + 3], atol=1e-10, rtol=0.0
            )
            if i // 2 % 2:
                torch.testing.assert_close(
                    row("updated"), row("neutral"), atol=1e-10, rtol=0.0
                )

    def test_delayed_evidence(self):
        now = torch.tensor(
            [[0.5] * 4, [0.5, 0.5, 0.502, 0.498], [0.5] * 4], dtype=torch.float64
        )
        later = now.new_tensor([[0.5, 0.5, 0.51, 0.49]] * 3)
        chosen, used = own.select_scores(now, later, torch.tensor([True, True, False]))
        self.assertEqual(used.tolist(), [True, False, False])
        torch.testing.assert_close(chosen[0], later[0])
        torch.testing.assert_close(chosen[1:], now[1:])
        self.assertEqual(own.choose(chosen).argmax(1).tolist(), [2, 2, 0])
