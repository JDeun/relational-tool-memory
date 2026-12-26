"""Tests of correction and paired inference for R1660–61."""

import unittest

import numpy as np
import rtm_trust_reliability_fault_score as score

fault = score.fault


class FaultChecks(unittest.TestCase):
    def test_intervention(self):
        rng = np.random.default_rng(166001)
        z = rng.uniform(size=(2, 64, 4, 2))
        z /= z.sum((2, 3), keepdims=True)
        q = rng.uniform(size=(2, 64))
        s = rng.uniform(-0.1, 0.1, size=(2, 64))
        s[:, 0] = 0
        p, w = fault.simulate(z, q, s)
        for k in (4, 5):
            np.testing.assert_array_equal(p[k, :, :40], p[2, :, :40])
        np.testing.assert_array_equal(p[5, :, 40:], p[0, :, 40:])
        self.assertGreater(abs(p[2, :, 40:] - p[0, :, 40:]).max(), 1e-6)
        self.assertGreater(abs(w[1, :, 17:40] - w[0, :, 17:40]).max(), 1e-6)
        with self.assertRaises(AssertionError):
            fault.repair(z, q, s, np.array([40]), s[:, 40:41])

    def test_difference_of_paired_harms(self):
        y = np.zeros((64, 64))
        p = np.zeros((6, 64, 64))
        w = np.ones((4, 64, 64, 3)) / 3
        counts = np.ones((5, 64))
        p[3, :, 16:40] = 0.5
        p[2, :, 16:40] = 0.25
        row = score.measure(p, w, y, counts)
        self.assertEqual(row["mitigation"]["gain"], 3 / 16)
        self.assertTrue(row["mitigationSupported"])
        p[1, :, 16:40] = 1
        p[0, :, 16:40] = 1
        row = score.measure(p, w, y, counts)
        self.assertGreater(row["mitigation"]["gain"], 0)
        self.assertFalse(row["mitigationSupported"])
