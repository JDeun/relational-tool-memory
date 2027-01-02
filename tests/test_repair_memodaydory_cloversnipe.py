import unittest

import numpy as np
import rtm_repair_memodaydory_cloversnipe as t


class Sealed(unittest.TestCase):
    def test_separation(self):
        r = np.random.default_rng(88700)
        o, z = t.pool(r, 32)
        a = t.preference(o)
        x = t.log(o, z, r.random(len(a)), 0.0)
        np.testing.assert_array_equal(x.action, a)
        np.testing.assert_array_equal(x.propensity, 1)
        np.testing.assert_array_equal(x.reading, t.probe(o, z, a))
        self.assertEqual(len(x), 3)

    def test_other(self):
        r = np.random.default_rng(88701)
        o, z = t.panel(r, 3, 24)
        y = t.probe(o, z, np.zeros(24, int))
        np.testing.assert_array_equal(
            y, t.probe(o, z._replace(draw=1 - z.draw), np.zeros(24, int))
        )
        b = t.probe(o, z._replace(original=None), np.ones(24, int))
        self.assertEqual(len(b), 24)
