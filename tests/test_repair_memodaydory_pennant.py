"""Small pre-registered guard and state-transfer checks."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_pennant as p
    from rtm_repair_memodaydory_model import recurrent


@unittest.skipIf(torch is None, "torch")
class Pennant(unittest.TestCase):
    def test_partition(self):
        g = torch.tensor([[[-5.0], [-33.0], [0.0], [0.0], [0.0]]])
        self.assertEqual(p.partition("adaptive", g), ([1, 1, 3], False))
        self.assertEqual(p.partition("shared", g), ([5], True))
        self.assertEqual(p.partition("chunk", g), ([5], True))
        with self.assertRaises(ValueError):
            p.planning(-g)

    def test_state(self):
        q = torch.ones((1, 5, 1, 2), dtype=torch.float64)
        k = q[:, :, None]
        v = torch.tensor([1, 2, 3, 4, 5], dtype=q.dtype).reshape(1, 5, 1, 1, 1)
        beta = torch.ones_like(v[..., 0]) * 0.4
        g = torch.tensor([0, -17, -16, -0.3, -0.8], dtype=q.dtype).reshape(1, 5, 1)
        args = (q, k, v, g, beta)
        self.assertEqual(p.partition("adaptive", g), ([2, 3], False))
        torch.testing.assert_close(
            p.adaptive(*args), recurrent(*args), rtol=1e-12, atol=1e-12
        )

    def test_schedule(self):
        self.assertEqual(len(set(p.order())), 24)
        with self.assertRaises(ValueError):
            p.check({"runs": []})
        with self.assertRaises(ValueError):
            p.solver("unknown")
