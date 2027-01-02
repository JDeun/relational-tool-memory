import unittest

import numpy as np
import rtm_dialog_learn as m


class LearnTests(unittest.TestCase):
    def test_history(self):
        d = {"first": [list("ppq")], "second": [[list("xxx"), list("xyy")]]}
        f = m.features(d)
        np.testing.assert_equal(f[1], [1, 1, 0, 0])
        np.testing.assert_equal(f[2], [0, 0, 0, 0])
        np.testing.assert_equal(f[4], [1, 1, 1, 1])
        d["weights"] = "inaccessible"
        d["labels"] = []
        np.testing.assert_equal(m.features(d), f)

    def test_intercept(self):
        x = np.ones((4, 3))
        y = np.arange(4)
        (got,) = m.ridge(x, y, x)
        np.testing.assert_allclose(got, y.mean())
        self.assertEqual(
            m.masses(np.array([-2, 9, -2, 9]), 2), [[1000000, 32000000]] * 2
        )

    def test_dual(self):
        x = np.arange(50).reshape(5, 10) % 7
        y = np.arange(5.0)
        z = (x - x.mean(0)) / x.std(0)
        (got,) = m.ridge(x, y, x)
        np.testing.assert_allclose(
            got,
            z @ np.linalg.solve(z.T @ z + np.eye(10), z.T @ (y - y.mean())) + y.mean(),
        )

    def test_direct(self):
        x = np.array([[1, 1], [0, 0], [0, 0], [1, 1]], float)
        y = np.array([16, 2, 2, 16], float)
        d, n = m.direct(x, y, x)
        self.assertEqual(n, 4)
        self.assertEqual(d["stay"], d["pattern"])
        self.assertGreater(d["quad"][0][0], d["quad"][0][1])
