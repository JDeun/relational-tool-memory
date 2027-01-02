import unittest

import numpy as np
import rtm_repair_memodaydory_leafmartin as h


class Matched(unittest.TestCase):
    def test_full_reset(self):
        p = np.array([0.18, 0.21, 0.5, 0.11])
        np.testing.assert_equal(
            h.next_odds(np.array([1.0, -1.0, 0.2]), (np.arange(4.0) + 1, p, 1.0)),
            h.encode(p),
        )

    def test_roles(self):
        self.assertEqual(len(set(h.ARMS)), 16)
        self.assertEqual(h.paths()[0], (23, 30, 34))
