import unittest

import rtm_repair_memodaydory_firhavenlark as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(416166001, 416166002))
        self.assertEqual(z["method"], "bridge")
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

    def test_closed_components(self):
        v = torch.eye(10, dtype=torch.float64)[None, :, :, None]
        m = v.new_tensor([[0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]])
        for local in (True, False):
            r = own.compose(m, 0.025, local)
            out = own.route(v, r)
            own.close(out, own.matrix(v[:, None], r)[:, 0])
            self.assertAlmostEqual(float(out[0, 3, 3, 0]), 1.0 if local else 0.975)
            self.assertAlmostEqual(float(out[0, 0, 9, 0]), 0 if local else 0.0125)
            self.assertAlmostEqual(
                float(out[0, 6, 9, 0]), 0.0375 + (0.025 if local else 0.0125)
            )
