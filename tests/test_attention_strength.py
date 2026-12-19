import unittest

import torch

from research.runtime.rtm_attention_strength import confidence, modulate


class AttentionStrengthTest(unittest.TestCase):
    def test_order(self):
        x = torch.zeros(4, 2, 8, dtype=torch.float64)
        x[:, 0, 4:7] = x.new_tensor(
            [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.2, 0.3, 0.1]]
        )
        expected = x.new_tensor([0.0, 0.0, 1.0, 0.1])
        for _ in range(3):
            torch.testing.assert_close(confidence(x), expected)
            x[:, 0, 4:7] = x[:, 0, 4:7].roll(1, 1)
        x[0, 0, 4:7] = 0.4
        with self.assertRaises(ValueError):
            confidence(x)

    def test_write_is_local(self):
        v = torch.randn((3, 8, 2), requires_grad=True)
        s = v.new_tensor([0.0, 0.4, 1.0])
        copy = v.detach().clone()
        out = modulate(v, s)
        torch.testing.assert_close(v, copy)
        torch.testing.assert_close(out[..., 0], v[..., 0])
        torch.testing.assert_close(out[-1], v[-1])
        self.assertFalse(out[0, :, 1].any())
        out.sum().backward()
        torch.testing.assert_close(v.grad[..., 1], s[:, None].expand(-1, 8))
        with self.assertRaises(ValueError):
            modulate(v, s + 1)
        with self.assertRaises(ValueError):
            modulate(v, s[:2])
