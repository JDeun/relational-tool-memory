"""Independent checks of supplemental wording and candidate counts."""

import unittest

import numpy as np
from rtm_repair_memosplit_slices import attribution, sensitivity


class Slices(unittest.TestCase):
    def test_omit_only_reviewed_families(self):
        group, kind = divmod(np.arange(128), 8)
        y = np.zeros((128, 8), int)
        keep = np.ones((2, 128, 8), bool)
        keep[:, :, 0] = False
        a = np.zeros((2, 128, 8, 34), int)
        a[0, [6, 14, 38, 54, 70], 1, 0] = 1
        a[1, 7, 1, 0] = 1
        a[:, :, 0] = 1
        counts = sensitivity(a, y, keep, group, kind)
        np.testing.assert_equal(counts[:, 0], [123, 122])

    def test_correct_aggregate_can_differ_from_top_rule(self):
        kind = np.arange(128) % 8
        reply = np.tile(kind % 2, (2, 1))
        keep = np.ones((2, 128, 8), bool)
        keep[:, :, 0] = False
        y = np.zeros((128, 8), int)
        logits = np.zeros((2, 5, 4, 128, 3, 8))
        pick = np.broadcast_to(
            (kind ^ 1)[None, None, None, :, None], logits.shape[:-1]
        ).copy()
        logits[:, :, :, 0, 1, 1] = 1
        logits[:, :, :, 1, 1, 2] = 1
        logits[:, :, :, 2, 1, 0] = 1
        pick[:, :, :, 1, 2] = 1
        pick[:, :, :, 0, 1] = 0
        tally = attribution(logits, pick, reply, y, keep, kind)
        np.testing.assert_equal(tally, np.broadcast_to([126, 0, 1, 1], tally.shape))
