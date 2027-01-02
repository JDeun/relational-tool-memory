import unittest

import numpy as np
import rtm_repair_memodaydory_willowsiskin as m


class Filter(unittest.TestCase):
    def test_wait(self):
        w = np.array([0.5, 0.5])
        rows = np.array([[0.75, 0.25], [1 / 3, 2 / 3]])
        a, b = m.filter_rows(w, w, rows, 0.5)
        np.testing.assert_allclose(b, [5 / 11, 6 / 11])
        np.testing.assert_allclose(a, [[0.5, 0.5], [0.625, 0.375]])
        np.testing.assert_allclose(m.trust(w, w, rows, "wait", 0), [rows[1], rows[0]])
        np.testing.assert_allclose(m.trust(w, w, rows, "wait", 1), [w, w])

    def test_age(self):
        w = np.array([0.7, 0.3])
        p = np.array([0.5, 0.5])
        rows = np.ones((2, 2))
        for mode in ("early", "wait", "age"):
            np.testing.assert_allclose(
                m.trust(w, p, rows, mode, 0.5), [[0.6, 0.4], [0.55, 0.45]]
            )
