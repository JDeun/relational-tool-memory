import unittest

import rtm_repair_memodaydory_foxglove as p
import torch


class Bounds(unittest.TestCase):
    def check(self, values, gate, choice):
        z = torch.tensor([[values]], dtype=torch.float64)
        g = torch.tensor([[gate]], dtype=torch.float64)
        return bool(p.screen(z, g, torch.tensor([[choice]])).item())

    def test_signed_gate(self):
        self.assertFalse(self.check([-0.125, -0.75, 0.25, -1], [1, 1, -1, -1], 2))
        self.assertTrue(self.check([-0.125, -0.75, 0.25, -1], [1, 1, -1, -1], 3))

    def test_equal_after_fee(self):
        self.assertTrue(self.check([0.5, 0.5625, 0.125, 1], [1] * 4, 1))
        self.assertFalse(self.check([0.5, 0.55, 0.125, 1], [1] * 4, 1))
        self.assertFalse(self.check([0.5, 0.58, 0.125, 1], [1] * 4, 3))

    def test_unreliable(self):
        for x in [0.0, 1e-40, float("inf"), float("nan")]:
            self.assertTrue(self.check([0.75, x, 0.25, 1], [1] * 4, 1))
        self.assertTrue(self.check([0.75, 0.2, 0.25, 1], [1, 0, 1, 1], 1))

    def test_known_denominator(self):
        z = torch.tensor(
            [[[0.0625, 0.125, 0.03125, 1.0], [0.0625, 0.15, 0.02, 1.0]]],
            dtype=torch.float64,
        )
        self.assertEqual(
            p.screen(z, torch.ones_like(z), torch.tensor([[1, 3]]), True).tolist(),
            [[True, False]],
        )

    def test_dense_grid(self):
        axis = torch.arange(1, 19, dtype=torch.float64) / 19
        vals = torch.cartesian_prod(axis, -axis, axis).unsqueeze(0)
        gate = vals.new_tensor([[-2.0, 0.03125, 0.7, -1.1]])[None]
        z = torch.cat([vals, torch.ones_like(vals[..., :1])], -1) * gate
        code = p.v.recover(z, gate, True)[0]
        mask = p.screen(z, gate, code)
        exact = p.v.recover(z, gate, False)[0]
        self.assertTrue(torch.equal(code[~mask], exact[~mask]))
        self.assertTrue(bool(mask.any()) and bool((~mask).any()))
