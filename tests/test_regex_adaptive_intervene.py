"""One observed bit per shared history, including the no-audit branch."""

import unittest

import numpy as np
import rtm_regex_adaptive_intervene as m


class AdaptiveInspection(unittest.TestCase):
    def test_new_inputs(self):
        questions, replies = m.run_checks(20)
        self.assertEqual(len(set(questions[:, :, 1].flat)), 40)
        np.testing.assert_array_equal(
            replies, np.tile([[0, 0], [1, 0], [1, 1]], (20, 1, 1))
        )
        for j in (0, 1, 2):
            actions = np.full(20, j)
            y = m.route(actions, replies)
            expected = ([-1, -1, -1], [0, 1, 1], [0, 0, 1])[j]
            np.testing.assert_array_equal(y, np.tile(expected, (20, 1)))
            other = replies.copy()
            if j:
                other[:, :, 2 - j] ^= 1
            else:
                other ^= 1
            np.testing.assert_array_equal(y, m.route(actions, other))

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            m.route(np.array([3]), np.array([[[0, 0], [1, 0], [1, 1]]]))
