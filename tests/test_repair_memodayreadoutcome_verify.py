"""Small independent cases for the two-schedule comparison."""

import unittest

import numpy as np
import rtm_repair_memodayreadoutcome_verify as audit


def example():
    shape = (2, 2, 2, 4, 5)
    sites = np.broadcast_to(np.arange(8), (*shape, 8)).copy()
    sites[..., 4, 7] = 0
    copies = np.zeros_like(sites)
    copies[..., 4, 7] = 1
    replies = np.ones_like(sites)
    replies[..., 4, 7] = -1
    prob = np.full((*shape, 32), 0.25)
    prob[..., 4, 0] = 0.75
    prob[..., 0, 1] = 0.5
    return {
        "old": np.ones((2, 32), int),
        "prob": prob,
        "site": sites,
        "copy": copies,
        "reply": replies,
    }


class Recheck(unittest.TestCase):
    def test_three_site_types_and_rollback(self):
        bank = example()
        choices = audit.choices(bank)
        np.testing.assert_array_equal(choices[:, 0, 0, 0, 1, 0], [0, 2, 8, 8, 0, 2, 0])
        np.testing.assert_array_equal(choices[:, 0, 0, 0, 1, 1], [8, 6, 8, 4, 8, 6, 8])
        np.testing.assert_array_equal(choices[:, 0, 0, 0, 1, 7], [8, 6, 8, 8, 8, 8, 6])
        bank["reply"][0, 0, 0, 3, 0, 0] = -1
        with self.assertRaises(AssertionError):
            audit.choices(bank)

    def test_truth_and_hybrid_partition(self):
        ticks = audit.choices(example())
        scores = np.broadcast_to(
            np.arange(9)[None, None, :, None, None] - 7, (2, 8, 9, 16, 16)
        )
        labels = np.ones((16, 16, 2), int)
        labels[..., 1] = 0
        truth = np.ones((2, 2, 32), int)
        truth[1] = -1
        ctx = audit.contexts(scores, labels, truth, ticks)
        np.testing.assert_array_equal(ctx[0, 0, 0, :, 0, 0], [16, 0, 32, 32, 16, 16, 0])
        np.testing.assert_array_equal(ctx[..., 0, :] + ctx[..., 1, :], 32)
        ticks[5, ..., 1, 0] = 8
        with self.assertRaises(AssertionError):
            audit.contexts(scores, labels, truth, ticks)

    def test_intervals(self):
        ctx = np.zeros((2, 2, 5, 2, 7, 5, 16))
        ctx[..., 0, :, :] = 2
        ctx[..., 1, :, :] = 3
        ctx[..., 2, :, :] = 1
        result = audit.bounds(ctx)
        np.testing.assert_array_equal(result[..., 0, :], 0)
        np.testing.assert_array_equal(result[..., 1, :], -16)
        np.testing.assert_array_equal(result[..., 2, :], 16)
        np.testing.assert_array_equal(result[..., 3, :], 32)

    def test_mask(self):
        gain = np.full((2, 2, 5, 2, 7), 1.0)
        ci = np.ones((*gain.shape, 2))
        hooks = np.array([[True, False], [True, True]])
        gain[0, 0, 3, 1, 2] = -1
        gain[0, 0, 3, 1, 3] = -1.0001
        ci[1, 1, 2, 0, 3, 0] = 0
        valid = audit.gates(gain, ci, True, hooks)
        self.assertTrue(valid[0, 0, 3, 2])
        self.assertFalse(valid[0, 0, 3, 3])
        self.assertFalse(valid[1, 1, 2, 3])
        self.assertFalse(valid[0, 1].any())
        self.assertFalse(audit.gates(gain, ci, False, hooks).any())
