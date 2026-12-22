"""R7410. Synthetic paired displays and fixed single-display key contrasts."""

import unittest

import numpy as np
from rtm_repair_keybudget_check import rebuild


class KeyBudgetCheck(unittest.TestCase):
    def setUp(self):
        self.logits = np.zeros((25, 320, 2))
        self.old = np.zeros((160, 2, 9), np.int8)
        self.selected = 8
        for stage, margins in (
            (19, (8, 6)),
            (20, (5, 1)),
            (23, (9, -6)),
            (24, (9, -1)),
            (1, (4, 6)),
            (2, (7, -2)),
        ):
            self.logits[stage, 64:, 0] = np.tile(margins, 128)
        self.old[32:, :, 3] = [1, 1]
        self.old[32:, :, 1] = [-1, 1]
        self.old[32:, :, 2] = [1, -1]

    def test_separate_displays_and_original_action_convention(self):
        votes = rebuild(self.logits, self.selected, self.old)
        self.assertEqual(votes.shape, (128, 2, 2, 6))
        self.assertEqual(votes.dtype, np.int8)
        expected = np.array(
            [
                [[1, 1, 0, -1, 1, -1], [-1, 1, 0, 1, -1, 1]],
                [[-1, 1, 1, -1, 1, -1], [1, 1, -1, 1, -1, 1]],
            ]
        )
        np.testing.assert_array_equal(votes, np.tile(expected, (128, 1, 1, 1)))

    def test_swapping_actions_and_labels_exchanges_sampled_displays_only(self):
        before = rebuild(self.logits, self.selected, self.old)
        permuted = self.logits.reshape(25, 160, 2, 2)[:, :, ::-1, ::-1].reshape(
            25, 320, 2
        )
        after = rebuild(permuted, self.selected, self.old)
        np.testing.assert_array_equal(after, before[:, ::-1])

    def test_all_stages_and_continuous_difference_before_vote(self):
        rng = np.random.default_rng(7410)
        raw = rng.normal(size=(25, 320, 2)).astype(np.float32)
        raw[23:25, 64:66] = 0
        raw[23, 64, 0] = 5e-13
        raw[23, 65, 0] = 2e-12
        m = raw[:, :, 0].astype(float) - raw[:, :, 1].astype(float)
        paired = np.sign(m[:, ::2] - m[:, 1::2])
        self.old[..., 1] = paired[1:3].T
        for j in range(9):
            start = 3 + 2 * j
            self.old[..., 3] = paired[start : start + 2].T
            votes = rebuild(raw, j, self.old)
            contrast = m[start, 64:] - m[start + 1, 64:]
            expected = np.sign(contrast.reshape(128, 2) * [1, -1])
            np.testing.assert_array_equal(votes[:, :, 0, 0], expected)
            np.testing.assert_array_equal(votes[0, :, 0, 2], [0, -1])

    def test_rejects_changed_previous_votes_or_layout(self):
        for key in (1, 3):
            bad = self.old.copy()
            bad[159, 1, key] *= -1
            with self.assertRaises(ValueError):
                rebuild(self.logits, self.selected, bad)
        with self.assertRaises(ValueError):
            rebuild(self.logits, 9, self.old)
        with self.assertRaises(ValueError):
            rebuild(self.logits[:-1], self.selected, self.old)
        self.logits[0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            rebuild(self.logits, self.selected, self.old)
