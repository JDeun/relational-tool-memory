import unittest

import numpy as np
import rtm_repair_memodaydory_southbankauk as g


class Shift(unittest.TestCase):
    def test_blind(self):
        for x, y in zip(g.history(169356001, 0, 20), g.history(169356001, 6, 20)):
            np.testing.assert_array_equal(x, y)

    def test_unlinked(self):
        par = g.d.COEF.copy()
        par[1] = 0
        np.testing.assert_array_equal(g.evidence(g.history(169356002, 4, 20), par), 1)

    def test_dynamic(self):
        par = g.e.train(169356003)[0]
        for k in range(8):
            g.trial(169356010 + k, k, par, 48)
