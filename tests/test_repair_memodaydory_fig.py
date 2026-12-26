import unittest

import rtm_repair_memodaydory_fig as f
import torch


class TestFig(unittest.TestCase):
    def test_encode(self):
        base = torch.arange(24, dtype=f.DT)[None, :] / 7
        op = torch.eye(24, dtype=f.DT)[:8]
        b = f.axes(op)
        m = torch.tensor([[0.0, 1.0, 1.0, 0.0], [0.6, 0.7, 0.1, 0.45]], dtype=f.DT)
        for mode in f.MODES:
            change = f.encode(base, b, m, mode)
            torch.testing.assert_close(f.decode(base + change, b, mode), m)
            self.assertEqual(float((change @ op.T).abs().max()), 0)
            if mode in f.STEP:
                self.assertLessEqual(
                    change.norm(dim=-1).max().item(), f.STEP[mode] + 1e-12
                )

    def test_invalid(self):
        a = torch.tensor([[0.5, 2.0, 0.8, -0.2]], dtype=f.DT)
        self.assertEqual(f.valid(a).tolist(), [[0.5, 1.0, 0.5, 0.0]])

    def test_half_period(self):
        eye = torch.eye(4, dtype=f.DT)
        m = torch.full((1, 4), 0.5, dtype=f.DT)
        base = m * f.STEP["small"]
        out = base + f.encode(base, eye, m, "small")
        torch.testing.assert_close(f.decode(out, eye, "small"), m)
