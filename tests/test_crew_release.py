import unittest

import numpy as np
from crew_release import Direct, Pairs, calibration, display, record


class ReleaseTest(unittest.TestCase):
    def test_twin(self):
        c = np.array([1, 0])
        for flip in (0, 1):
            for error in (0, 1):
                self.assertEqual(
                    display(np.ones(2, int), c, False, flip, error).sum(),
                    2 * (1 ^ flip ^ error),
                )
                self.assertEqual(
                    display(np.ones(2, int), c, True, flip, error).sum(), 1
                )

    def test_abstention(self):
        a = np.array([[0, 1], [1, 0], [0, 1], [1, 0]])
        p = np.array([[0.1, 0.9], [0.1, 0.9], [0.5, 0.5], [0.1, 0.9]])
        cases = Pairs(
            None, None, None, np.array([0.20, 0.40, 0.01, 0.1]), None, a, 1 - a
        )
        out = record(p, cases)
        self.assertEqual(out["test"], [1, 0, 0, 1])
        self.assertEqual(out["station"], [[1, 0], [0, 0], [0, 0], [0, 1]])

    def test_orientation(self):
        h = np.zeros((3, 12, 2), int)
        h[1, :, 1] = 1
        h[2, :6, 1] = 1
        m, o = calibration(h)
        self.assertEqual(m.tolist(), [6, 6, 0])
        self.assertEqual(o.tolist(), [0, 1, 0])
        y = np.zeros(3, int)
        a = np.ones(3, int)
        fit = Direct((h, y, a, a, o, y)).predict(h, y, a)
        np.testing.assert_allclose(fit[0], 1 - fit[1])
        np.testing.assert_allclose(fit[2], 0.5)
