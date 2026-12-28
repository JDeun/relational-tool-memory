import unittest

import numpy as np
import rtm_repair_memodaydory_lilacfalcon as t


class Groups(unittest.TestCase):
    def test_fixed(self):
        ix = np.array([1, 3, 38, 47])
        self.assertEqual(
            t.groups(ix, 48, "aligned").tolist(), [list(range(16)), list(range(32, 48))]
        )
        compact = t.groups(ix, 48, "compact")
        self.assertEqual(compact.shape, (1, 16))
        np.testing.assert_array_equal(np.unique(compact), ix)

    def test_empty(self):
        self.assertEqual(len(t.groups(np.array([], int), 32, "compact")), 0)
