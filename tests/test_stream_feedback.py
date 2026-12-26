import unittest

import numpy as np
import rtm_carry_online_budget_stream_feedback as m


class FeedbackTests(unittest.TestCase):
    def test_pairs(self):
        p = np.array([[0.1, 0.5, 0.2, 0.3], [0.7, 0.6, 0.2, 0.3]])
        for flip in (True, False):
            pick = m.select(p, flip)
            np.testing.assert_array_equal(pick, [True, flip])
            np.testing.assert_array_equal(
                m.gather(np.arange(4), pick), [0, 2 if flip else 3]
            )
        with self.assertRaises(ValueError):
            m.select(p[:, :3], True)

    def test_reply_arrives_after_prediction(self):
        values = np.array([[0.25, 0.5, 0.8, 0.1], [0.75, 0.5, 0.1, 0.9]])
        p, w = m.checked(values, np.array([1, 0, 1, 1]))
        self.assertEqual(w[0, 0], 0.5)
        self.assertAlmostEqual(w[0, 1], 0.725)
        self.assertAlmostEqual(w[0, 2], 0.7025)
        self.assertAlmostEqual(w[2, 2], 0.75)
        self.assertLess(m.verify(p, np.array([1, 0, 1, 1]), w), 1e-12)

    def test_extreme(self):
        p, y = (
            np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0]]),
            np.array([0, 1, 1, 1]),
        )
        p, w = m.checked(p, y)
        self.assertLess(m.verify(p, y, w), 1e-10)
        with self.assertRaises(ValueError):
            m.checked(p, y + 1)
