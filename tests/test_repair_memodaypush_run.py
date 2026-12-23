import unittest
from types import SimpleNamespace

import torch
from rtm_repair_memodaypush_run import build, contrast


class MockNet:
    def __init__(self, hidden):
        self.hidden = hidden
        self.block = torch.nn.Identity()
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[None, self.block])
        )

    def __call__(self, input_ids, **kwargs):
        self.out = self.block(self.hidden)
        return SimpleNamespace(
            past_key_values=SimpleNamespace(get_seq_length=lambda: input_ids.shape[-1])
        )


class WriteTest(unittest.TestCase):
    def test_direction_norm_and_degeneracy(self):
        a = torch.tensor([3.0, 4.0])
        b = torch.tensor([-4.0, 3.0])
        torch.testing.assert_close(contrast(a, b), torch.tensor([10.0, 5.0]) / (5**0.5))
        torch.testing.assert_close(contrast(a, 2 * a), a)
        torch.testing.assert_close(contrast(a * 0, b), a * 0)
        self.assertEqual(contrast(a.half(), b.half()).dtype, torch.half)

    def test_pre_attention_once(self):
        h = torch.randn(4, 5, 8)
        net = MockNet(h)
        build(net, torch.ones(4, 5), 4, (3, 1), [(1, 1), (2, 3), (3, 1)], (2, 3))
        torch.testing.assert_close(net.out[0], h[0])
        torch.testing.assert_close(net.out[:, :4], h[:, :4])
        torch.testing.assert_close(net.out[1, 4], h[1, 1])
        torch.testing.assert_close(net.out[2, 4], contrast(h[2, 3], h[2, 1]))
        torch.testing.assert_close(net.out[3, 4], contrast(h[3, 1], h[3, 3]))
        self.assertFalse(net.block._forward_pre_hooks)
        with self.assertRaises(ValueError):
            build(net, torch.ones(4, 5), 4, (4, 0), [(1, 4)], (1,))
        self.assertFalse(net.block._forward_pre_hooks)
