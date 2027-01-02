import unittest

import rtm_repair_memodaydory_maplelakeknot as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(412366001, 412366002))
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
            self.assertEqual(len(z["log"]["r"][i]), 10)
            torch.testing.assert_close(
                row("updated")[: t + 2], row("neutral")[: t + 2], atol=1e-10, rtol=0.0
            )
            if z["damage"][i] == 0:
                self.assertEqual(p["updated"][i], p["repair_updated"][i])

    def test_order(self):
        r = torch.arange(10, dtype=torch.float64).view(1, 10) / 9
        policy = own.Policy()
        d = policy.preference(r)
        torch.testing.assert_close(d, -policy.preference(1 - r))
        self.assertEqual(d.tolist()[0][:4], [-1.0, -1.0, 1.0, 0.0])
        x = torch.eye(10, dtype=r.dtype).view(1, 10, 10, 1)
        out = own.base.route(x, d)
        torch.testing.assert_close(out, own.base.matrix(x[:, None], d)[:, 0])
        self.assertAlmostEqual(float(out[0, 0, 2, 0]), 0.1)
        self.assertAlmostEqual(float(out[0, 1, 1, 0]), 1.0)
        self.assertAlmostEqual(float(out[0, 2, 2, 0]), 1.0)
        self.assertAlmostEqual(float(out[0, 3, 3, 0]), 1.0)
        self.assertAlmostEqual(float(out[0, 4, 7, 0]), 0.1)
        q = r.new_tensor([[0.5, 0.5]])
        m = r.new_tensor([[[0.499999999, 0.500000001], [0.5, 0.5]]])
        torch.testing.assert_close(policy.trust(q, q, m), q, atol=0.0, rtol=0.0)
