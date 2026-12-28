import unittest

import numpy as np
import rtm_repair_memodaydory_stormfinch as t


class Effects(unittest.TestCase):
    def test_conditional(self):
        for e in [0.02, 0.1, 0.5, 0.9]:
            q = np.array([[0.7, 0.2], [0.7, 0.2]])
            prop = np.array([1 - e, e])
            raw = (None, q, np.array([0, 1]), prop, np.array([0.0, 1.0]))
            self.assertAlmostEqual(prop @ t.target(raw), 1.5)

    def test_agreement(self):
        r = np.random.default_rng(88707)
        m, o, _x, b = t.train(r, 0.1, 48)
        p, l = t.d.decode(m, o)
        a = t.actions(b, o, p, l)
        np.testing.assert_array_equal(a["dr"], a["clip"])
