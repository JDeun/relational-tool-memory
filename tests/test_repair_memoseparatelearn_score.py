import unittest

import numpy as np
from rtm_repair_memoseparatelearn_score import summarize


class LearnScore(unittest.TestCase):
    def test_fold_guard(self):
        g = np.full((2, 16, 5, 17, 7), 0.50)
        g[..., 0, 0] = 0.53
        g[0, :4, :, 0, 1] = 0.53
        g[1, :8, :, 0, 1] = 0.53
        g[1, ..., 8, 4] = 0.52
        y = summarize(g)
        np.testing.assert_array_equal(y["keep"], [True, False])
        np.testing.assert_array_equal(y["directPass"], [True, False])
        np.testing.assert_allclose(y["gain"][:, 0], [0.0225, 0.015])
