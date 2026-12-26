import unittest

import numpy as np
import rtm_repair_memowhichside_score as s


class TestChanges(unittest.TestCase):
    def test_perfect(self):
        votes = np.broadcast_to(s.labels()[None, ..., None], (2, 4, 1024, 2, 5))
        pair = np.broadcast_to(s.target(), (2, 4, 1024))
        order = np.zeros((2, 4, 1024, 5, 4), dtype=np.int8)
        order[..., 1] = 1
        order[..., 2] = -1
        scores = s.groups(votes, pair, order)
        np.testing.assert_array_equal(
            scores[0, 0, 0, 0], [0.75, 0.5625, 0.0625, 0.625, 0.625]
        )
        np.testing.assert_array_equal(scores[1, 3, 2, 1], [0.875, 0.75, 0, 0.75, 0.75])
        np.testing.assert_array_equal(scores[0, 5, 1, 5], [1, 1, 0, 1, 1])

    def test_zero(self):
        v = np.zeros((2, 4, 1024, 2, 8), dtype=np.int8)
        order = np.zeros((2, 4, 1024, 5, 4), dtype=np.int8)
        y = s.evaluate({"vote": v[..., 0, :]}, {"vote": v}, {"order": order})
        np.testing.assert_array_equal(y["overall"][..., 0], 0.5)
        self.assertFalse(y["keep"].any())
