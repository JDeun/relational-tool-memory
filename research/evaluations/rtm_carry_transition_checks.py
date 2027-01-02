"""Regression tests for R1620 crossings and R1621 additive accounting."""

import unittest

import numpy as np
import rtm_carry_transition_score as score


class TransitionChecks(unittest.TestCase):
    def test_both_directions(self):
        before = np.array([False, False, True, True])
        after = np.array([False, True, False, True])
        original, rise, either = score.trial.corrections(before, after)
        self.assertFalse(original.any())
        np.testing.assert_array_equal(rise, [False, True, False, False])
        np.testing.assert_array_equal(either, [False, True, True, False])

    def test_contribution_denominator(self):
        names = score.direct.phases.NAMES
        phase = np.tile(np.repeat(np.arange(len(names)), 6), (1, 2, 1))
        matched = np.array([[True, False]])
        gate = np.zeros_like(phase, bool)
        masks = score.trial.corrections(gate, phase == 2)
        gain = np.where(matched[..., None], -3.0, 4.0) * np.ones_like(phase)
        groups = score.decompose(
            gain, phase, matched, gate, masks, {k: {"matched": -3.0} for k in names}
        )
        first = groups["inspectionFault_matched"]["parts"]["first_temporary_cross"]
        self.assertEqual(first, {"n": 4, "gain": -2.0})
        self.assertEqual(groups["inspectionFault_unmatched"]["total"], 4.0)
