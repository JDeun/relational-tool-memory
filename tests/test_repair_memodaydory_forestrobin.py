import unittest

import rtm_repair_memodaydory_forestrobin as f
import torch


class Gate(unittest.TestCase):
    def test_head(self):
        w = torch.arange(1, 9, dtype=f.D)[None, :] / 36
        y = torch.linspace(0.05, 0.85, 32, dtype=f.D).reshape(1, 4, 8)
        u = f.serial(w, y, f.D)
        self.assertTrue(torch.allclose(u[:, -1], w * y.prod(1)))
        for dtype in f.TYPES.values():
            state = f.execute(f.tiny(w, y), dtype).squeeze(-1)
            self.assertEqual(state.shape, u.shape)
            self.assertTrue(torch.allclose(state.double(), u, rtol=0, atol=0.002))
