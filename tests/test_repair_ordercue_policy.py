import unittest

import numpy as np
import rtm_repair_ordercue_policy as p


class Order(unittest.TestCase):
    def test_reorder(self):
        h = np.tile(
            [["first", "a"], ["second", "b"], ["first", "b"], ["second", "a"]], (16, 1)
        )
        labels = p.H[:, np.arange(64) % 2] * np.tile([1, 1, -1, -1], 16)
        result = p.cue(h, labels)
        self.assertTrue((result == np.array([1, 1, 0, 0])[:, None]).all())
        np.testing.assert_array_equal(p.cue(h, -labels), result)
        for ix in ([2, 1, 0, 3], [1, 0, 3, 2]):
            j = (4 * np.arange(16)[:, None] + ix).flatten()
            np.testing.assert_array_equal(p.cue(h[j], labels[:, j]), result)
        h[1] = h[0]
        with self.assertRaises(ValueError):
            p.cue(h, labels)
