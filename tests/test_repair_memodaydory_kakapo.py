"""Small non-orthogonal update and routing examples."""

import unittest

import rtm_repair_memodaydory_kakapo as k
import torch


class Hand(unittest.TestCase):
    def test_backwards(self):
        # The second key already predicts 3, so the first read in the
        # orthogonal direction is zero. The next x read is (5/2 + 2)/2.
        keys = torch.tensor([[[[1, 0, 0]], [[0.6, 0.8, 0]]]], dtype=torch.float64)
        values = keys.new_ones(1, 2, 2, 2)
        values[:, 0] *= 10
        values[:, 1] *= 3
        rates = keys.new_full((1, 2, 2), 0.5)
        decay = rates[:, 0]
        first, prior = k.replay(
            keys.new_tensor([[[0, 1, 0]]]), keys, values, rates, decay, None
        )
        torch.testing.assert_close(first, torch.zeros_like(first))
        self.assertIs(prior[0], keys)
        self.assertIs(prior[1], values)
        self.assertIs(prior[2], rates)
        last, carry = k.replay(
            keys[:, 0], keys[:, :1], values[:, :1] / 5, rates[:, :1], decay, prior
        )
        torch.testing.assert_close(last * 3**0.5, torch.full_like(last, 2.25))
        self.assertIsNone(carry)

    def test_group(self):
        raw = torch.arange(4 * 48).view(4, 48)
        keys = torch.arange(4 * 3 * 2 * 3).view(4, 3, 2, 3)
        values = torch.arange(4 * 3 * 4 * 2).view(4, 3, 4, 2)
        rates = values[..., 0]
        mask = torch.tensor([False, True, False, True])
        for groups, start in [((1,), 1), ((0, 1), 0)]:
            pack, (a, b, c) = k.select((raw, (keys, values, rates)), mask, groups)
            torch.testing.assert_close(pack, raw[1::2])
            torch.testing.assert_close(a, keys[1::2, :, start:])
            torch.testing.assert_close(b, values[1::2, :, 2 * start :])
            torch.testing.assert_close(c, rates[1::2, :, 2 * start :])
