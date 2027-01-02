import unittest

import numpy as np
import rtm_repair_livevalue_data as d


class Paths(unittest.TestCase):
    def test_declared_receipts(self):
        labels = np.tile(np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]]), (1, 32))
        rng = np.random.default_rng(7237)
        state = rng.integers(0, 4, (17, 4, 2, 2, 2, 16))
        C = rng.random(state.shape)
        y, c = d.histories(labels, state, C)
        np.testing.assert_array_equal(y[0], y[2])
        np.testing.assert_array_equal(c[:3], np.ones((3, 16)))
        np.testing.assert_array_equal(np.where(y[0] != y[1])[0], np.arange(16, 24))
        for j, i in np.ndindex(3, 16):
            path = (
                3 * j,
                (i + j) % 4,
                ((i >> 2) + j) % 2,
                ((i >> 3) + j) % 2,
                (i + (i >> 2) + j) % 2,
                i,
            )
            self.assertEqual(C[path], c[3 + j, i])
            np.testing.assert_array_equal(
                labels[state[path], :4], y[j + 3, 4 * i : 4 * i + 4]
            )
