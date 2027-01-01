import unittest

import rtm_repair_memodaydory_aldermistkite as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(422566001, 422566002))
        self.assertEqual(z["method"], "renewed")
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

            log = z["log"]
            weights = torch.tensor(log["signals"]["belief"][i], dtype=torch.float64)
            scores = torch.tensor(log["signals"]["evidence"][i], dtype=torch.float64)
            rate = torch.tensor(log["timing"][i], dtype=torch.float64)
            torch.testing.assert_close(weights[t + 1], weights.new_full((4,), 0.25))
            torch.testing.assert_close(
                own.renew(
                    weights[t + 1 : -1], scores[t + 2 :], torch.arange(1, 19 - t)
                ),
                weights[t + 2 :],
            )
            torch.testing.assert_close(
                rate[t + 1 :], own.act(own.Policy().choose(weights[t + 1 :]))
            )

            self.assertEqual(rate[t + 1].tolist(), [0.0, 0.0])
            torch.testing.assert_close(row("common"), row("once"), atol=1e-10, rtol=0.0)

    def test_reentry(self):
        p = torch.full((1, 4), 0.25, dtype=torch.float64)
        tied = p.new_tensor(
            [[0.1, 0.2, 0.35, 0.35], [0.3, 0.1, 0.3, 0.3], [0.1, 0.4, 0.4, 0.1]]
        )
        self.assertEqual(own.choose(tied).argmax(1).tolist(), [1, 0, 1])
        picks = []
        for age, values in enumerate(
            [[0.1, 0.5, 0.9, 0.1], [1.0, 0.05, 0.09, 0.01], [0.01, 0.5, 0.05, 0.95]], 1
        ):
            p = own.renew(p, p.new_tensor([values]), torch.tensor([age]))
            picks.append(int(own.choose(p).argmax()))
        self.assertEqual(picks, [2, 0, 3])
