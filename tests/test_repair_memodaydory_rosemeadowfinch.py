import unittest

import numpy as np
import rtm_repair_memodaydory_rosemeadowfinch as g


class Info(unittest.TestCase):
    def test_cases(self):
        plan, table = g.tables()
        for k in g.m.CASES:
            g.trial(156256100 + k, k, plan, table, 32)

    def test_one(self):
        x = g.copy_likelihood([np.ones((8, 2), bool)])
        np.testing.assert_allclose(x, 0.25)

    def test_proof(self):
        w = np.ones((3, 5, 4))
        for mode in range(3):
            np.testing.assert_array_equal(g.compare(w, mode), 0.5)
