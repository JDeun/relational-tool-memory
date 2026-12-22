"""Synthetic crossed resampling with analytically known reader contrasts."""

import unittest

import numpy as np
from rtm_repair_memofollowprobe_cross import cross


class TestProbeCross(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(934)
        self.group = np.concatenate([rng.permutation(256) % 16 for _ in range(32)])
        self.truth = rng.integers(2, size=(8192, 2, 2), dtype=bool)
        self.actions = np.broadcast_to(
            ~self.truth[None, ..., None, None], (2, 8192, 2, 2, 2, 23)
        ).copy()

    def test_joint_weights_and_direct_reselection(self):
        # Give two direct choices complementary wins on a crossed pattern.
        stream = np.arange(8192) // 256
        same = (stream % 2) == (self.group % 2)
        for strategy, reader, mask in (
            (1, 0, np.ones(8192, bool)),
            (0, 0, stream % 2 == 0),
            (1, 1, self.group < 8),
            (1, 3, self.group == 0),
            (1, 2, same),
            (1, 10, np.ones(8192, bool)),
            (1, 11, same),
            (0, 22, ~same),
        ):
            self.actions[0, mask, :, :, strategy, reader] = self.truth[mask]
        self.actions[1, :, 0, 1, 1, 0] = self.truth[:, 0, 1]
        saved = self.actions.copy()
        interval = cross(self.actions, self.truth, self.group)
        np.testing.assert_array_equal(saved, self.actions)
        rng = np.random.default_rng(819006)
        s = rng.integers(32, size=(4096, 32))
        g = rng.integers(8, size=(4096, 2, 8))
        g[:, 1] += 8
        s_even = (s % 2 == 0).mean(1)
        g_even = (g % 2 == 0).mean((1, 2))
        frac = s_even * g_even + (1 - s_even) * (1 - g_even)
        expected = np.column_stack(
            [
                1 - s_even,
                np.full(4096, 0.5),
                1 - (g == 0).mean((1, 2)),
                1 - frac,
                np.minimum(frac, 1 - frac),
            ]
        )
        self.assertEqual(interval.shape, (2, 5, 2))
        np.testing.assert_array_equal(
            interval[0], np.percentile(expected, [2.5, 97.5], axis=0).T
        )
        np.testing.assert_array_equal(interval[1], 0.25)

    def test_no_advantage_and_fixed_weights(self):
        # Both strategies produce identical answers regardless of sentence order.
        self.actions[..., 0] = self.truth[None, ..., None]
        self.actions[..., 11] = self.truth[None, ..., None]
        interval = cross(self.actions, self.truth, self.group.astype(np.uint8))
        np.testing.assert_array_equal(interval[:, [0, 4]], 0)
        np.testing.assert_array_equal(interval[:, 1:4], 1)

    def test_invalid_balance_and_shapes(self):
        broken = self.group.copy()
        other = 256 + np.flatnonzero(broken[256:512] != broken[0])[0]
        # Overall totals are unchanged, but the stream-by-family cells are not.
        broken[[0, other]] = broken[[other, 0]]
        for group in (broken, self.group + 1, self.group.astype(float)):
            with self.assertRaises(ValueError):
                cross(self.actions, self.truth, group)
        with self.assertRaises(ValueError):
            cross(self.actions[..., :22], self.truth, self.group)
        with self.assertRaises(ValueError):
            cross(self.actions, self.truth.astype(int), self.group)
