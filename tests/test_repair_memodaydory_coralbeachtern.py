import unittest

import numpy as np
import rtm_repair_memodaydory_coralbeachtern as v


class Trust(unittest.TestCase):
    def test_update(self):
        rng = np.random.default_rng(264966001)
        prior = rng.normal(size=16)
        prob = 0.5
        state = v.l.start()
        log = np.zeros(16)
        off = 0.0
        for n in range(24):
            p = v.l.mix((state, log), prior)
            ev = rng.uniform(0.05, 0.95, size=2)
            prob = prob * (p @ ev) / ((prob * p + (1 - prob) * v.OFF) @ ev)
            state, m = v.l.advance(state, ev, [1] * (n + 1))
            log += np.log(m)
            off += np.log(v.OFF @ ev)
            self.assertAlmostEqual(prob, v.confidence((state, log), prior, off))

    def test_identical(self):
        self.assertAlmostEqual(
            v.confidence((None, np.zeros(16)), np.ones(16), 0.0), 0.5
        )
