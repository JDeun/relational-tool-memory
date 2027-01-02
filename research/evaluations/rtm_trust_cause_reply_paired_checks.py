"""Check the paired likelihood and trust comparisons on controlled examples."""

import unittest

import numpy as np
import rtm_trust_cause_reply_paired_score as study


class PairedReply(unittest.TestCase):
    def test_omission_is_mixture(self):
        ev = np.array([[0.3, 0.6], [0.1, 0.2], [0.4, 0.5]])
        z = np.zeros((3, 2, 4, 2))
        z[0, :, 0, 0] = 1
        z[1, :, 1, 1] = 1
        z[2, :, 0, 0] = [0.75, 0.9]
        z[2, :, 1, 1] = [0.25, 0.1]
        w = study.trial.pairs.mixture(ev, z)
        np.testing.assert_allclose(w, [[0.75, 0.9], [0.25, 0.1]], rtol=0, atol=1e-12)
        z[2, 0, 0, 0] += 0.001
        with self.assertRaises(AssertionError):
            study.trial.pairs.mixture(ev, z)

    def test_condition_and_tie(self):
        d = np.ones((2, 4, 2, 8, 64))
        d[0, ..., :4] = 0
        d[1, ..., 4:8] = 0
        w = np.zeros((2, 8, 4, 2, 8, 64))
        w[1, 0, ..., :32] = 0.5
        w[0, 0, ..., 48:] = 0.25
        v = study.contrast(d, w, np.ones((10, 64)))["internal"]
        self.assertEqual(
            (v["higher"], v["lower"], v["ties"]), (24 * 64, 16 * 64, 16 * 64)
        )
        self.assertAlmostEqual(v["gain"], 8 / 56)
