import unittest

import numpy as np
import rtm_repair_memodaydory_rushstilt as m


class Receiver(unittest.TestCase):
    def test_availability(self):
        w = np.full(4, 0.25)
        e = np.array([1.0, 1.0, 2.0, 2.0])
        self.assertEqual(m.recipient(1, 0, w, e), 0)
        self.assertEqual(m.recipient(1, 1, w, e), 2)
        self.assertEqual(m.recipient(1, 2, w, e), 2)
        self.assertEqual(m.recipient(2, 1, w, e), 0)
        self.assertEqual(m.recipient(3, 1, w, e), 0)
        self.assertEqual(len(set(m.ARMS)), 38)

    def test_cutoff(self):
        w = np.full(4, 0.25)
        self.assertEqual(m.recipient(1, 3, w, np.array([9.0, 0.3, 1.0, 1.0])), 0)
        self.assertEqual(m.recipient(1, 3, w, np.array([1.0, 3.0, 3.0, 1.0])), 0)
        self.assertEqual(
            m.recipient(1, 3, w, np.array([1.0, 1.0, 1.0 + 1.0e-14, 1.0])), 0
        )
        self.assertEqual(
            m.recipient(1, 3, w, np.array([1.0, 1.0, 1.0 + 1.0e-10, 1.0])), 2
        )

    def test_mass(self):
        w = np.array([0.2, 0.3, 0.4, 0.1])
        e = np.array([0.5, 0.4, 1.0, 2.0])
        self.assertEqual(m.recipient(1, 2, w, e), 3)
        self.assertEqual(m.recipient(1, 2, w, e, True), 2)

    def test_move(self):
        w = np.array([0.2, 0.3, 0.4, 0.1])
        e = np.array([0.5, 0.4, 1.0, 2.0])
        p = (w * e) / (w @ e)
        z = m.base.encode(w)
        y = [m.decode(m.shift(z, (e, w, 1, d, 0.25))) for d in [0, 3]]
        np.testing.assert_allclose(
            y[1] - y[0], 0.2 * p[1] * np.array([-1.0, 0, 0, 1]), atol=1.0e-14
        )
        self.assertAlmostEqual(sum(y[1]), 1)
        np.testing.assert_allclose(
            y[0], m.decode(m.previous.transition(z, (e, w, 1, 0.25, False, False)))
        )
