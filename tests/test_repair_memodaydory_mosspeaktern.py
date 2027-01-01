import unittest

import rtm_repair_memodaydory_mosspeaktern as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(412166001, 412166002))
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
            self.assertEqual(len(z["log"]["r"][i]), 10)
            torch.testing.assert_close(
                row("updated")[: t + 2], row("neutral")[: t + 2], atol=1e-10, rtol=0.0
            )
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_mass(self):
        r = torch.arange(10, dtype=torch.float64).view(1, 10) / 9
        v = torch.eye(10, dtype=r.dtype).view(1, 10, 10, 1)
        d = own.Policy().preference(r)
        out = own.route(v, d)
        torch.testing.assert_close(out, own.matrix(v[:, None], d)[:, 0])
        torch.testing.assert_close((out + own.route(v, -d)) / 2, own.route(v, d * 0))
        torch.testing.assert_close(out.sum(2), v.sum(2))
        torch.testing.assert_close(
            (out - own.route(v, d * 0)).squeeze(-1) @ r.T,
            0.05 * d.square().unsqueeze(-1),
        )
        self.assertAlmostEqual(float(out[0, 0, 1, 0]), 0.05 * 8 / 9)
        self.assertAlmostEqual(float(out[0, 1, 1, 0]), 0.90 + 0.05 * 10 / 9)
        self.assertAlmostEqual(float(out[0, 3, 3, 0]), 1.0)
