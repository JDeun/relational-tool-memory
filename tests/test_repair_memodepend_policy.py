import unittest

import numpy as np
import rtm_repair_memodepend_policy as p


class TestHistory(unittest.TestCase):
    def test_sign(self):
        n = np.array([[1, 1, 1, 1], [0, 1, 3, 0], [1, 0, 1, 2], [4, 0, 0, 0]])
        np.testing.assert_array_equal(p.decide(n), [1, 0, 2, 1])
        np.testing.assert_array_equal(p.decide(n), p.decide(n[:, [0, 2, 1, 3]]))
        with self.assertRaises(ValueError):
            p.decide(n + 1)

    def test_totals(self):
        n, w = p.counts()
        np.testing.assert_array_equal(w.sum(1), 80**4)
        np.testing.assert_array_equal(w @ n, p.MASS * 4 * (80**3))
        np.testing.assert_array_equal(p.MASS[:, 2] + p.MASS[:, 3], 20)

    def test_interventions(self):
        def call(x):
            if x == 999:
                raise ValueError("Query leaked")
            return x

        a = p.execute([("x", (call, call), (3,), (999,), (7,), (999,))])
        np.testing.assert_array_equal(a[0, :, 2], ["3", "7"])
