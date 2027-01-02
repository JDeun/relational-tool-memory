import unittest

import numpy as np
import rtm_repair_memodaydory_seagreyowl as g


class Cost(unittest.TestCase):
    def test_threshold(self):
        mask = np.array([[1, 0], [0, 0]])
        self.assertEqual(g.ledger(mask, 2), [0, 0, 0, -1])
        self.assertEqual(g.ledger(mask, 1), [1, 1, 0, -1])

    def test_width(self):
        self.assertTrue(all(768 % w == 0 for w in g.WIDTHS))
