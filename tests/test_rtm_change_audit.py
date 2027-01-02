import base64
import unittest

import numpy as np
from rtm_change_audit import (
    MODES,
    NEW,
    config,
    decide,
    paired,
    predict_pair,
    returns,
    unpack,
)
from rtm_change_world import panel


class AuditTests(unittest.TestCase):
    def test_exact_generation_other_seed(self):
        for public in (True, False):
            actual = panel(71, public)
            mu, y = config(71, public)
            np.testing.assert_array_equal(mu, actual.mu)
            np.testing.assert_array_equal(y, actual.outcomes)

    def test_observation(self):
        x = np.array([[[1, 1, 0], [0, 0, 1]]])

        def decode(code):
            return unpack(base64.b64encode(bytes(code)), x)

        a, y = decode([4, 5])
        self.assertEqual(a.tolist(), [[2, 2]])
        self.assertEqual(y.tolist(), [[0, 1]])
        with self.assertRaises(AssertionError):
            decode([5, 5])
        with self.assertRaises(AssertionError):
            decode([6, 5])

    def test_returns(self):
        self.assertEqual(returns(np.array([1] + [2] * 18 + [1])), 1)
        self.assertEqual(returns(np.array([1] + [2] * 17 + [1])), 0)

    def test_pair(self):
        p = np.array([[0.2, 0.8, 0.5], [0.45, 0.65, 0.8]])
        target = np.array([[0.2, 0.6, 0.8], [0.6, 0.2, 0.82]])
        hits, mse = predict_pair(p, target, np.array([2, 1]))
        self.assertEqual(hits.tolist(), [[True, True, True], [False, True, False]])
        self.assertAlmostEqual(mse[0], 0.02)

    def test_bootstrap_keeps_strata(self):
        x = np.repeat([0.0, 2.0, 4.0], 64)
        r = paired(x, 99, True)
        self.assertEqual((r["low"], r["high"]), (2.0, 2.0))
        self.assertLess(r["worst"], 2.0)

    def test_no_weak_gate(self):
        stats = {
            f: {
                k: {"advantage": {"worst": 1, "mean": 1}, "tail_advantage": {"mean": 1}}
                for k in MODES
            }
            for f in (*NEW, "pooled")
        }
        diag = {k: {"delta": {"net": [1, 2, 3]}} for k in MODES}
        self.assertTrue(decide(stats, diag)["pass"])
        for k in MODES:
            stats["pooled"][k]["advantage"]["worst"] = 0
            self.assertEqual(decide(stats, diag)["pass"], k in ("external", "joint"))
            stats["pooled"][k]["advantage"]["worst"] = 1
        diag["mute"]["delta"]["net"][1] = 0
        self.assertFalse(decide(stats, diag)["pass"])
