import unittest

import numpy as np
import rtm_repair_casewrite_policy as p


class MatchedDirect(unittest.TestCase):
    def test_history(self):
        index = np.array(list(np.ndindex(8, 2, 2, 2)))
        x = np.eye(2)[index[:, 2]]
        labels = 1 - 2 * index[:, 2]
        score = p.historical(x, index, labels)
        np.testing.assert_allclose(score, labels)
        x[1] = x[3]
        with self.assertRaises(ValueError):
            p.historical(x, index, labels)

    def test_label_isolation(self):
        index = np.array(list(np.ndindex(8, 2, 2, 2)))
        x = np.random.default_rng(7054).normal(size=(64, 16))
        labels = 1 - 2 * index[:, 2]
        changed = index.copy()
        changed[:, 2] = 1 - changed[:, 2]
        np.testing.assert_array_equal(
            p.historical(x, index, labels), p.historical(x, changed, labels)
        )

    def test_margin(self):
        x = np.arange(24).reshape(6, 2, 2)
        np.testing.assert_allclose(p.margin(x), 0)
