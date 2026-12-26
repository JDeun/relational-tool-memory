"""Synthetic logs for cross-checking immediate review and delayed replay."""

import unittest

import numpy as np
from rtm_repair_memotimed_filter import infer
from rtm_repair_memotimed_replay import _schedule, replay


def records():
    rng = np.random.default_rng(5132)
    initial = rng.integers(4, size=(2, 128))
    obs, flag, reply = rng.integers(2, size=(3, 2, 128, 24))
    obs[..., 0] = 1
    flag[..., 0] = 1
    reply[..., 0] = 0

    def reveal(t, mask):
        return np.where(mask, reply[..., t, None], -1)

    return dict(
        initial=initial, obs=obs, flag=flag, **infer(initial, obs, flag, reveal)
    )


class TimedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = records()

    def test_exact_review_precedes_the_action(self):
        h = self.h
        paths = replay(h)
        self.assertFalse(np.shares_memory(h["paths"], paths))
        # Initial joint state probabilities are (1,1,3,3)/8 after the
        # report. The first and bad-flag arms receive a contrary original.
        np.testing.assert_array_equal(h["gain"][:, :, 0], 1 / 8)
        np.testing.assert_array_equal(h["pre"][:, :, 0], 2)
        np.testing.assert_array_equal(
            paths[:, :, 0], np.tile([2, 0, 2, 2, 0, 2], (2, 128, 1))
        )
        taken = (h["review"] >= 0).reshape(2, 128, 4, 6, 6)
        np.testing.assert_array_equal(taken[..., :5].sum(axis=3), 1)
        self.assertFalse(taken[..., 5].any())

    def test_shadow_timing_and_later_review(self):
        h = self.h
        paths = replay(h)
        taken = h["review"][..., 0] >= 0
        # Hiding the first review must reproduce the never-review path
        # two ticks later, as the second block cannot yet have reviewed.
        panel, row, step = np.nonzero(taken[..., :6])
        np.testing.assert_array_equal(
            h["shadow"][panel, row, step], paths[panel, row, step + 2, 5]
        )
        self.assertTrue(taken[..., 23].any())
        np.testing.assert_array_equal(h["shadow"][..., 22:], -1)
        # Some reviews immediately precede the next block's review.
        panel, row = np.nonzero(taken[..., 11] & taken[..., 12])
        self.assertGreater(len(row), 0)
        bad = h["shadow"].copy()
        bad[panel, row, 11] ^= 1
        with self.assertRaisesRegex(AssertionError, "shadow"):
            replay({**h, "shadow": bad})

    def test_thresholds_and_alternating_services(self):
        gain = np.zeros((256, 24))
        flag = np.zeros((256, 24), dtype=np.int64)
        gain[:, [0, 7, 12]] = [0.20 - 5e-13, 0.20 - 2e-12, 0.19]
        gain[:, [9, 14]] = [0.15 - 5e-13, 0.15 - 2e-12]
        gain[:, 18] = 0.5  # Wrong service in the last block.
        flag[:, [1, 2, 7, 9, 15, 21]] = 1
        selected = _schedule(gain, flag)
        for arm, times in enumerate(
            (
                [0, 9, 16, 23],
                [0, 7, 12, 19],
                [2, 9, 14, 21],
                [4, 11, 16, 23],
                [2, 7, 16, 21],
                [],
            )
        ):
            np.testing.assert_array_equal(np.flatnonzero(selected[0, :, arm]), times)

    def test_reject_mismatched_and_invalid_events(self):
        h = self.h
        for name in ("gain", "paths", "pre"):
            x = h[name].copy()
            x.flat[0] = 0
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay({**h, name: x})
        for arm, value, message in (
            (1, 1, "consistency"),
            (4, -1, "timing"),
            (5, 0, "timing"),
        ):
            review = h["review"].copy()
            review[0, 0, 0, arm] = value
            with self.subTest(arm=arm), self.assertRaisesRegex(AssertionError, message):
                replay({**h, "review": review})
        with self.assertRaisesRegex(ValueError, "flag"):
            replay({**h, "flag": h["flag"].astype(float)})
        with self.assertRaisesRegex(ValueError, "gain"):
            replay({**h, "gain": np.full_like(h["gain"], np.nan)})
