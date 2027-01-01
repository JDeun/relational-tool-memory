import unittest

import rtm_repair_memodaydory_amberpondfinch as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(424366001, 424366002))
        self.assertEqual(z["method"], "evidence_scale")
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

            r = z["log"]["r"][i]
            scale = 8.0 * sum(
                m * (abs(a) + abs(b)) for m, a, b in zip(r[:10], r[10:20], r[20:30])
            )
            self.assertTrue(
                all(
                    k[0] == 1.0 and abs(k[1] - scale) < 1e-10
                    for k in z["log"]["timing"][i][t + 1 :]
                )
            )
            torch.testing.assert_close(
                row("updated")[: t + 3], row("output_d")[: t + 3], atol=1e-10, rtol=0.0
            )
            if i // 2 % 2:
                torch.testing.assert_close(
                    row("updated"), row("neutral"), atol=1e-10, rtol=0.0
                )

    def test_amplitude(self):
        r = torch.zeros((3, 32), dtype=torch.float64)
        r[:, :2] = 0.5
        r[1, 10] = 0.5
        r[1, 11] = -0.5
        r[2] = r[1] * 1.0
        r[2, 10:30] *= 0.0001
        torch.testing.assert_close(
            own.evidence(r), r.new_tensor([0.0, 1.0, 0.0001]), rtol=0.0, atol=1.0e-14
        )
        self.assertEqual(float(own.calibrated(r, 3)[0, 0, -1]), 0.0)
