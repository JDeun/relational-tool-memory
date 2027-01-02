import unittest

import numpy as np
import rtm_repair_memodaydory_plainsnowfinch as a


class TestEvidence(unittest.TestCase):
    def test_proof(self):
        self.assertEqual(a.proof(), ["37/50", "36/37", "4/13", "4/5", "39/64"])

    def test_intervention(self):
        rng = np.random.default_rng(160156001)
        cp = np.arange(8192) % 2
        p = a.Past(rng, cp, 8)
        before = p.flag.copy()
        log = p.run("flip")
        np.testing.assert_array_equal(p.flag, before)
        for k, rate in enumerate(a.RATE):
            self.assertAlmostEqual(
                (log.request == log.response)[:, k::2].mean(), rate, delta=0.02
            )

    def test_restore(self):
        for k in a.CASES:
            self.assertLess(a.trial(160156100 + k, k, 64)["error"], 2e-12)

    def test_no_gain(self):
        p = a.Past(np.random.default_rng(160156200), np.ones(32, int), 3)
        np.testing.assert_array_equal(a.evidence(p.run("stay")), 0)
