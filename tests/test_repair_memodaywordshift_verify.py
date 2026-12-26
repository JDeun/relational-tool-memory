"""Synthetic counterexamples for the independent R9546 checks."""

import unittest

import numpy as np
import rtm_repair_memodaywordshift_verify as audit

eq = np.testing.assert_array_equal


class SwitchAudit(unittest.TestCase):
    def test_strict_endpoint_sign(self):
        values = np.array([[0, 0, 1, -1, 2], [3, 4, -4, -4, -3], [1, -1, 0, -2, 3]])
        eq(audit.change(values), [True, False, True, False, False])
        eq(audit.change(values), audit.change(values[::-1]))

    def test_switch_and_lexical_defer(self):
        ref = np.zeros((10, 9, 16, 16))
        ref[2] = 2
        ref[7] = -3
        ref[7, 4] = 2
        margin = np.ones((16, 16))
        margin[0, :2] = 0
        hint = np.zeros((16, 16), np.int8)
        hint[0, [0, 2]] = [1, -1]
        shifted = np.ones((2, 16, 16))
        shifted[0, 0, 1] = -1
        use, scores = audit.routes(ref, margin, hint, shifted)
        eq(use[:3, 0, :4], [[0, 1, 0, 0], [1, 0, 0, 1], [0, 0, 1, 1]])
        eq(scores[:3, 0, 0, :4], [[2, -3, 2, 2], [-3, 2, 2, -3], [2, 2, -3, -3]])
        eq(scores[:5, 4], 2)
        eq(scores[8], scores[0, ::-1])
        eq(scores[9], scores[0])

    def test_independent_direct_decisions(self):
        ref = np.zeros((10, 9, 16, 16))
        ref[2] = 3
        ref[5] = np.arange(-4, 5)[:, None, None]
        ref[6] = ref[5] + 5
        # X changes sign. Z has the same slope but stays positive.
        use, scores = audit.routes(
            ref, np.ones((16, 16)), np.zeros((16, 16)), np.zeros((2, 16, 16))
        )
        eq(use[3], True)
        eq(use[4], False)
        eq(scores[3, 0], -4)
        eq(scores[3, 4], 3)
        eq(scores[4], 3)
        eq(scores[5:7], ref[5:7])
        eq(scores[7], scores[3])

    def test_acceptance_boundaries(self):
        s = {
            "gain": np.full((2, 3, 2, 10), 8.0),
            "ci": np.ones((2, 3, 2, 10, 2)),
            "restored": np.asarray(True),
            "improved": np.array([True, False]),
            "superior": np.array([False, False]),
        }
        hooks = np.ones(2, bool)
        s["gain"][0, 0, 1, 1] = -1
        s["ci"][0, 0, 0, 3, 0] = 0
        s["gain"][1, 0, 1, 2] = -1.01
        audit.check_gates(s, hooks)
        with self.assertRaises(AssertionError):
            audit.check_gates(s, ~hooks)
        s["gain"][0, 0, 0, 2] = 7.99
        with self.assertRaises(AssertionError):
            audit.check_gates(s, hooks)
        s["improved"][0] = False
        audit.check_gates(s, hooks)
