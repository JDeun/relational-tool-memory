"""Synthetic closed-window and exact threshold tests for R6843."""

import unittest
from fractions import Fraction
from unittest.mock import call, patch

import numpy as np
import rtm_repair_envelope_verify as audit


class EnvelopeVerify(unittest.TestCase):
    def test_singletons_touching_both_tie_boundaries_and_both_slopes(self):
        e = Fraction(1, 10**12)
        left, right = (1 - e) / 2, (1 + e) / 2
        bounds = [
            (0, 0),
            (left, left),
            (right, right),
            (1, 1),
            (left, right),
            (0, left),
            (right, 1),
            (0, 1),
        ]
        signals = [(1, 1), (-1, -1), (0.5, -0.5), (-0.5, 0.5), (0, 0)]
        # Opposite slopes reward the same direction. Two nonzero constants
        # plus the all-zero signal exercise all three stationary signs.
        rewards = [1, -1, 0.5, 0.25, -1]
        signed = np.array([-2, 0, 0, 2, 0, 0, 2, 2]) + 0.25
        expected = 0.61375 + 0.21375 * signed / 5
        np.testing.assert_allclose(
            audit.sweep(signals, rewards, bounds), expected, rtol=0, atol=1e-15
        )

    def test_isolated_maximum_at_coincident_entry_and_exit(self):
        # s1=2^-28, s2=(5^12-1)*2^-28. The upper crossing of the
        # first signal equals the lower crossing of the second exactly.
        width = 2.0**-28
        y = 2.0**-12
        p = Fraction(2**28, 10**12)
        signals = [(width, 0), ((5**12 - 1) * width - y, y)]
        bounds = [(0, 1), (0, p), (p, 1), (p, p), (0, p / 2), (2 * p, 1)]
        result = audit.sweep(signals, [-1, 0.5], bounds)
        np.testing.assert_allclose(result[:4], 0.61375, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            result[4:], 0.61375 - 0.21375 / 4, rtol=0, atol=1e-15
        )
        # Simultaneous changes must not admit a transient higher total.
        cancelled = audit.sweep([(1, 1), (1, 1)], [1, -1], [(0, 1)])
        self.assertAlmostEqual(cancelled[0], 0.61375)

    def test_rounding_slope_before_rationalization_changes_sign(self):
        y = 2.0**-54
        r = 1e-12 + y
        self.assertEqual(1.0 + y, 1.0)
        self.assertLess(Fraction(r) - Fraction(y), audit.EPS)
        self.assertGreater((1 + Fraction(y)) * Fraction(r) - Fraction(y), audit.EPS)
        out = audit.sweep([(1.0, y)], [1.0], [(Fraction(r), Fraction(r))])
        self.assertAlmostEqual(out[0], 0.8275)
        with self.assertRaises(ValueError):
            audit.sweep([(1, 1)], [1], [(1, 0)])

    def test_ticket_windows_shared_across_damage_and_pinned_sources(self):
        history = np.zeros((48, 2, 2, 16, 2, 2))
        history[:, 0, ..., 0] = 0.75
        history[:, 0, ..., 1] = 0.25
        # One damage state is stationary. The other rewards positive or
        # negative choices depending on the ticket and the population.
        edge = np.ones((48, 2, 16))
        edge[:, 1] = 0.5
        edge[1::2] *= -1
        prob = np.full((2, 12, 48), 0.5)
        prob[:, 0] = [[0.25], [0.75]]
        prob[:, 1] = [[0.75], [0.25]]
        signs = np.array(
            [
                [[1, -1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1]],
                [[-1, 1], [1, 1], [0, 1], [1, 0], [1, 1], [1, 1]],
            ]
        )
        rate = 0.61375 + 0.21375 * 0.375 * np.tile(signs, (1, 1, 24))
        records = [
            {"history": history},
            {"probability": prob},
            {"edge": edge},
            {"rate": rate},
        ]
        pins = {i: str(i) for i in (6835, 6838, 6839, 6842)}
        with (
            patch.object(audit, "PINS", pins),
            patch.object(audit.io, "load", side_effect=records) as load,
        ):
            meta, result = audit.report()
        self.assertEqual(
            load.call_args_list,
            [
                call(audit.src.data.DEST, "6835"),
                call(audit.src.data.file(6838, "policy"), "6838"),
                call(audit.src.data.file(6839, "score"), "6839"),
                call(audit.src.DEST, "6842"),
            ],
        )
        self.assertEqual(meta["run"], 6843)
        self.assertTrue(result["passed"])
        self.assertLess(result["maxError"], 1e-15)
        np.testing.assert_allclose(result["checked"], rate, rtol=0, atol=1e-15)
        rate[-1, -1, -1] -= 2e-12
        with self.assertRaises(ValueError):
            audit.verify(history, prob, edge, rate)
        with self.assertRaises(ValueError):
            audit.verify(history, prob, edge, rate * np.nan)
