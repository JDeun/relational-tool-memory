import unittest

import numpy as np
import rtm_repair_memodaydory_polarjay as t


class Previsible(unittest.TestCase):
    def test_no_drift(self):
        r = np.random.default_rng(88711)
        m = t.d.train(r, 48)
        o, z = t.shifted(r, 24, 2)
        p, l = t.prepare(m, o, m[0][0])
        log = t.w.log(o, z, r.random(24), 0.1)
        np.testing.assert_array_equal(
            t.contributions(p, l, log, t.w.fire(o, z) @ np.array([2, 1])), 0
        )

    def test_delay(self):
        self.assertEqual(t.threshold(np.ones(128)), 8)
        self.assertEqual(t.threshold(-np.ones(128)), 0)
