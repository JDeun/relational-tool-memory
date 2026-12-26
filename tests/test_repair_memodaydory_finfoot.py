import unittest

import rtm_repair_memodaydory_finfoot as f
import torch


class Offset(unittest.TestCase):
    def test_manual_innovation(self):
        z = torch.tensor([[[[2.0], [4.0]]]], dtype=torch.double)
        k = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]], dtype=z.dtype)
        v = torch.tensor([[[[5.0]], [[6.0]]]], dtype=z.dtype)
        decay = torch.zeros((1, 1), dtype=z.dtype)
        beta = torch.tensor([[0.5, 0.75]], dtype=z.dtype)
        original = f.slate.advance(z, decay, beta, k, v)
        offset = f.slate.advance(torch.zeros_like(z), decay, beta, k, v)
        direct = f.linear(z, decay, beta, k)
        self.assertEqual(offset.flatten().tolist(), [2.5, 4.5])
        self.assertEqual(direct.flatten().tolist(), [1.0, 1.0])
        self.assertTrue(torch.equal(original - offset, direct))

    def test_normalize_per_head(self):
        x = torch.tensor(
            [[[[3.0, 4.0]], [[0.0, 0.0]], [[-2.0, 0.0]]]], dtype=torch.double
        )
        self.assertEqual(f.normalize(x).flatten().tolist(), [0.6, 0.8, 0, 0, -1, 0])

    def test_readout_diagnostics(self):
        x = torch.zeros((2, 2, 24), dtype=torch.double)
        x[:, :, 0] = torch.tensor([[-1, 1], [0, 0]])
        head = (torch.ones(24, dtype=x.dtype), 0)
        r = f.measure(x, head)
        self.assertEqual(r["both"], 1)
        self.assertEqual(r["positive_direction"], 1)
        self.assertEqual(r["zero_heads"], 14)
        self.assertEqual(r["mean_norm"], 0.5)
        err = f.differences(x, -x, head, (-head[0], 0))
        self.assertEqual(err["max_abs"], 2)
        self.assertEqual(err["sign_errors"], 2)
        self.assertEqual(err["refit_sign_errors"], 0)

    def test_costs(self):
        self.assertEqual(f.work(3)["mul_per_path"], 0)
        self.assertEqual(f.work(4)["extra_bytes_per_path"], 192)
        self.assertEqual(f.work(4)["linear_add_sub"], 120)
        self.assertEqual(f.work(4)["offset_add_sub"], 144)
        with self.assertRaises(ValueError):
            f.work(2)
