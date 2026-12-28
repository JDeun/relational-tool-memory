import unittest

import numpy as np
import rtm_repair_memodaydory_threadjay as t


class Complete(unittest.TestCase):
    def test_empty(self):
        z, p = t.compact(np.zeros((4, 4), int), 16, 10)
        self.assertEqual(z, 3 * (8 * 16**4) ** 2)
        self.assertTrue(all(x == z * 25 for row in p for x in row))

    def test_grammar(self):
        self.assertEqual(len(np.unique(t.grammar(32), axis=0)), 64)
