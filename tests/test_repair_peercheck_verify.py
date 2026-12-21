import unittest

import numpy as np
import rtm_repair_peercheck_verify as v


class Audit(unittest.TestCase):
    def test_paths(self):
        x = v.io.load(v.p.DEST, v.PINS[7321])
        v.paths(x)
        x["state"][2, 7, 2, 0, 1, 5, 0] ^= 1
        with self.assertRaises(AssertionError):
            v.paths(x)

    def test_summaries(self):
        a = np.random.default_rng(7323).random((4, 7, 8, 2, 85))
        v.compare(v.summary(a), v.s.summarize(a))
