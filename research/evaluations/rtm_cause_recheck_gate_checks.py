"""Prefix-only recheck gates and temporary exclusion limits."""

import unittest

import numpy as np
import rtm_cause_recheck_gate as gate
import rtm_trust_exclusion as exclusion


class GateChecks(unittest.TestCase):
    def test_tie_and_active_gate(self):
        x = np.full((4, 36, 3, 2, 2), 1 / 12)
        x[1, :, 1] *= 1.5
        x[1, :, 2] *= 0.5
        x[2, :, 2] *= 1.5
        x[2, :, 1] *= 0.5
        scores = np.full((4, 27), -0.1)
        prices = {k: np.zeros((8, 3)) for k in gate.learn.policy.METRICS}
        margins = gate.learn.policy.margins(x, prices)["value"][:, gate.learn.ACTIVE]
        choices, _ = gate.choose(x, prices, margins, scores, -scores)
        self.assertEqual(choices["never"], [0] * 4)
        self.assertEqual(choices["always"], [27] * 4)
        self.assertEqual(choices["whenChange"], [0, 27, 0, 0])
        self.assertEqual(choices["whenFault"], [0, 0, 27, 0])
        self.assertEqual(choices["directChange"], [0] * 4)

    def test_partial_exclusion_upper(self):
        p = np.array([[[0.3, 0.3]], [[0.2, 0.2]]])
        off = np.array([[[0.9, 0.9]], [[0.8, 0.8]]])
        y = np.array([[[1.0, 0]], [[1.0, 1]]])
        mask = np.array([[[True, True]], [[False, False]]])
        r = exclusion.upper(p, off, y, mask)
        self.assertAlmostEqual(r["bestRate"][0], 1 / 3)
        self.assertAlmostEqual(r["fixed"][0], 0.04)
        self.assertAlmostEqual(r["oracle"][0], 0.24)
        self.assertEqual(r["bestRate"][1], 0)
