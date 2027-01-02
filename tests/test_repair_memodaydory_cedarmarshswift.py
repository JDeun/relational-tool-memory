import unittest

import rtm_repair_memodaydory_cedarmarshswift as r
import torch


class TestSource(unittest.TestCase):
    def test_adjoint(self):
        self.assertEqual(len(r.SEEDS), 8)
        f = torch.arange(160, dtype=torch.float64).view(1, 2, 10, 2, 4).sin()
        ab = f.new_full((1, 2, 9), 0.3)
        rates = f.new_tensor([[0.6, 0.2, 0.25]])
        g = f.new_tensor([0.7])
        x = torch.eye(40, dtype=f.dtype).view(40, 2, 10, 2)
        h, d, _, _ = r.step.distribute473(
            x, ab.expand(40, -1, -1), rates.expand(40, -1)
        )
        r.close(
            r.pull477(f, ab, rates, g).view(40, 4),
            (0.7 * h + 0.3 * d).flatten(1) @ f.view(40, 4),
        )
        v = f.new_tensor([[1.0, 0.0, 3.0, 4.0]])
        r.close(r.roll477(v, v > 0), f.new_tensor([[4.0, 0.0, 1.0, 3.0]]))
        r.close(r.network477(f.new_zeros(1, 20, 4), r.init(60)), f.new_zeros(1, 20))

    def test_repair(self):
        z = r.study(range(450166001, 450166002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(
            z["switch"]["source_corrected"], z["switch"]["signed_corrected"]
        )
        self.assertEqual(len(z["switch"]["source_training"]), 7)
