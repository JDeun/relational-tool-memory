import unittest

import rtm_repair_memodaydory_saffronlakewren as own
import torch


class Verify(unittest.TestCase):
    def test_branch(self):
        z = own.study(range(422166001, 422166002))
        self.assertEqual(z["method"], "after_switch")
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

            self.assertTrue(
                all(k == [1.0, 4.0] for k in z["log"]["timing"][i][t + 1 :])
            )

    def test_switch_erases_a_preceding_write(self):
        # A symmetric bit channel erases any zero-marginal write made before it.
        b = torch.tensor([[[0.1, 0.2], [0.3, 0.4]]], dtype=torch.float64)
        m = b.new_zeros((1, 10))
        m[:, :2] = 0.5
        r = b.new_zeros((1, 2, 10))
        r[:, :, 0] = 0.25
        r[:, :, 1] = -0.25
        f = b.new_full(b.shape, 0.5)
        sign = b.new_ones((1, 1, 1))
        previous = own.residual.pair461(b, f, m, r, sign)
        own.close(previous, m[:, None, :, None].expand_as(previous))
        post = 0.5 * (b + b.flip(-1))
        x = own.Policy.post(post, m, r, sign)
        a = (x - m[:, None, :, None]) * post[:, :, None, :] * 0.1
        own.close(a.sum(2), torch.zeros_like(b))
        own.close(a.sum(3), torch.zeros_like(a[:, :, :, 0]))
        self.assertAlmostEqual(float(a[0, 0, 0, 0]), 0.0075)
        self.assertAlmostEqual(float(a[0, 1, 0, 0]), 0.0175)
