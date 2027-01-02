import unittest

import rtm_repair_memodaydory_meadowashlark as own
import torch


class VerifyEvidence(unittest.TestCase):
    def test_replay(self):
        z = own.study(range(438166001, 438166002))
        self.assertEqual(z["switch"]["method"], "evidence")
        self.assertEqual(len(z["gold"]), 8)
        pred = z["predictions"]
        for i, (t, *_) in enumerate(z["checks"]):
            for k, end in (
                ("switch_check", 20),
                ("flat_c470", t + 2),
                ("reverse471", t + 2),
                ("switch_full", 3),
                ("repair_switch", 0 if z["damage"][i] else 20),
            ):
                torch.testing.assert_close(
                    torch.tensor(pred["switch"][i][:end], dtype=torch.float64),
                    torch.tensor(pred[k][i][:end], dtype=torch.float64),
                    atol=1.0e-10,
                    rtol=0.0,
                )
            q, b, a = z["switch"]["evidence"][i]
            self.assertAlmostEqual(sum(q), 1.0, places=10)
            self.assertAlmostEqual(sum(b), 1.0, places=10)
            self.assertAlmostEqual(sum(x * y for x, y in zip(a, b)), 0.5, places=10)
            for j, signal in enumerate(z["switch"]["hist"][i]):
                self.assertEqual(sum(v > 0 for _, v in signal), 12 if j <= t else 2)

    def test_evidence(self):
        q = torch.tensor([[0.5, 0.5, 0, 0, 0, 0]], dtype=torch.float64)
        b = q.clone()
        b[0, :2] = b.new_tensor([0.75, 0.25])
        actual = own.allocation471(q, b, "evidence")
        own.close(actual[0, :2], q.new_tensor([0.53, 0.41]))
        own.close(actual + own.allocation471(q, b, "reverse"), torch.ones_like(actual))
        own.close(own.allocation471(q, q, "evidence"), torch.full_like(q, 0.5))
