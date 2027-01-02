import unittest

import numpy as np
import rtm_repair_memodaydory_glenmeadowkite as b


class Budget(unittest.TestCase):
    def test_ties(self):
        z = np.array([[4, 0.5], [3, 0.5], [3, 0.5], [1, 0.5]])
        self.assertEqual(b.threshold(z, 1), 3.0)
        self.assertEqual(b.threshold(z, 2), 1.0)

    def test_risk(self):
        for k in range(8):
            _, w, i, x, y, pred, _ = b.h.run(170356101 + k, k, 60, b.d.COEF)
            r, _m = b.odds(w, i, x, y, b.d.COEF)
            np.testing.assert_array_equal(pred["memory"] < 0, r > 1 + 1e-10)

    def test_compare(self):
        p = b.e.train(170356201)[0]
        for k in range(8):
            b.trial(170356301 + k, k, p, 2.3, 40)
