import unittest

import rtm_repair_memodaydory_valleybrooktern as r
import torch


class TestCoupling(unittest.TestCase):
    def test_marginals(self):
        self.assertEqual(len(r.SEEDS), 8)
        p = torch.tensor(
            [[0.0, 0.2, 0.3, 0.5], [0.25, 0.25, 0.25, 0.25]], dtype=torch.float64
        )
        l = p.new_tensor([[0.0, 0.2, 0.7, 0.9], [0.0, 1.0, 1.0, 0.0]])
        a = p.new_tensor([[1.0, -0.9, 0.7, 0.8], [0.2, -0.4, 0.7, 0.9]])
        h, d = r.factors477(a, p, l, False)
        r.close(l * h + (1 - l) * d, torch.ones_like(p))
        r.close((p * l * h).sum(1), (p * l).sum(1))
        r.close(h[1], torch.ones_like(h[1]))
        self.assertGreater((h[0] - 1).abs().max(), 0.05)
        u, v = r.factors477(torch.ones_like(p), p, l, False)
        r.close(u, v)

    def test_repair(self):
        z = r.study(range(450366001, 450366002))
        self.assertLess(z["stream_error"], 1.0e-10)
        self.assertEqual(z["switch"]["bind_corrected"], z["switch"]["source_corrected"])
        self.assertEqual(len(z["switch"]["bind_training"]), 5)
