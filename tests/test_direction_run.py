"""Exercise the same projection with distinct directions in one batch."""

import unittest

import rtm_direction_run as run
import torch


class DirectionTest(unittest.TestCase):
    def test_fold_exclusion_and_reversal(self):
        dev = torch.randn(128, 7, generator=torch.Generator().manual_seed(17))
        d = run.directions(dev)
        torch.testing.assert_close(d.norm(dim=1), torch.ones(17))
        rev = run.directions(dev.reshape(64, 2, 7).flip(1).reshape(128, 7))
        torch.testing.assert_close(d, -rev)
        dev[24:32] *= -1
        changed = run.directions(dev)
        self.assertTrue(torch.equal(changed[3], d[3]))
        self.assertFalse(torch.equal(changed[16], d[16]))
        with self.assertRaises(ValueError):
            run.directions(torch.ones_like(dev))

    def test_fold_integrity(self):
        pairs = torch.arange(128).reshape(64, 2)
        fold = (torch.arange(224) // 8).clamp_max(16)
        run.validate(pairs, fold)
        for invalid in [pairs.flip(0), pairs + 1, pairs - 1, pairs * 0]:
            with self.assertRaises(ValueError):
                run.validate(invalid, fold)

    def test_mixed_batch_changes_only_answer_position(self):
        ids = torch.tensor([[1, 2, 3, 4], [1, 3, 4, 5]])
        active = ids < 4
        h = torch.ones((2, 4, 3))
        keys = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]]).expand(2, 2, 3)
        d = torch.tensor([[0.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
        fold = torch.tensor([1, 0])
        theta = torch.ones((2, 3))
        state = torch.full((2, 3), torch.nan)
        saved = torch.full((2,), torch.nan, dtype=torch.float64)
        make = run.writer(theta, torch.tensor([1]), saved, fold, d, state)
        apply, writable = make([1, 0], ids, active)
        both = []
        for group in (keys, keys.flip(1)):
            actual, _ = apply(h, group, torch.ones(3), active)
            both.append(actual)
            self.assertTrue(torch.equal(actual[:, :-1], h[:, :-1]))
        expected = h.clone()
        amp = 0.05 * torch.tanh(saved).float() * h[:, -1].norm(dim=-1)
        expected[0, -1, 2] += amp[1]
        expected[1, -1, 1] += amp[0]
        self.assertTrue((amp > 0).all())
        torch.testing.assert_close(expected, both[0])
        torch.testing.assert_close(both[0] + both[1], 2 * h)
        torch.testing.assert_close(state, h[:, -1])
        self.assertEqual(int(writable.sum()), 2)
        self.assertTrue(writable[:, -1].all())
