"""Bound grouping effects and check the first-seed reference even with ties."""

import unittest

import numpy as np
from rtm_repair_memodaypack_policy import check
from rtm_repair_memodaypack_score import previous
from rtm_repair_memodaypack_verify import prior_calls


class Grouped(unittest.TestCase):
    def test_same_length_pair_need_not_mean_two_calls(self):
        mask = np.zeros((32, 4, 8), bool)
        mask[:, :2, :2] = True
        mask[:, 2] = True
        lengths = np.tile(np.arange(11, 19)[:, None], (32, 2))
        raw = {"lengths": lengths, "forwards": np.tile([8, 16, 8, 16], (32, 1))}
        counts = previous(lengths, mask)
        np.testing.assert_array_equal(counts, np.tile([10, 10, 8, 8], (32, 1)))
        np.testing.assert_array_equal(counts, prior_calls(raw, {"timedMask": mask}))
        np.testing.assert_array_equal(
            previous(lengths * 0 + 13, mask), np.tile([2, 2, 2, 1], (32, 1))
        )

    def test_reject_drift_and_count_mismatch(self):
        p = np.random.default_rng(44).integers(8, size=(22, 256, 32))
        o = np.tile(np.arange(32), 8).reshape(32, 8)
        pred = np.stack(
            [p[c, np.arange(256).reshape(32, 8), o] for c in (17, 17, 16, 16)], 1
        )
        earlier = {"timedOrder": o, "plan": np.tile(np.arange(4), (32, 1))}
        raw = {**earlier, "timedPred": pred}
        self.assertFalse(check(raw, p, earlier)[1].any())
        pred[2, 1, 3] = (pred[2, 1, 3] + 1) % 8
        _, diff, split = check(raw, p, earlier)
        np.testing.assert_array_equal(diff, [0, 1, 0, 0])
        np.testing.assert_array_equal(split, [1, 0])
        raw["timedOrder"] = o[::-1].copy()
        with self.assertRaises(AssertionError):
            check(raw, p, earlier)
