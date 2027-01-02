"""R1622–24. Direction, information boundary and extremum checks."""

import unittest

import numpy as np
import rtm_carry_attenuation as oracle


class FaultChecks(unittest.TestCase):
    def test_tie_keeps_and_non_rise_unchanged(self):
        mass = np.array(
            [[0.1, 0.2, 0.7], [0.4, 0.3, 0.3], [0.2, 0.7, 0.1], [0.2, 0.1, 0.7]]
        )
        law = np.stack([mass * 0.25, mass * 0.75], -1)
        rise = np.array([True, True, True, False])
        split = oracle.trial.trial.split
        np.testing.assert_array_equal(split(rise, law), [[1, 0, 0, 0], [0, 1, 1, 0]])
        np.testing.assert_array_equal(split(rise, law), split(rise, law[..., ::-1]))
        np.testing.assert_array_equal(split(rise, law)[:, :2], split(rise[:2], law[:2]))

    def test_continuous_sweep(self):
        p = np.array([[[0.7, 0.1, 0.2, 0.5]]])
        base = 1 - p
        y = np.array([[[1, 1, 0, 1]]])
        allowed = np.array([[[True, True, False, True]]])
        grid = np.linspace(0, 1, 101)[:, None, None, None]
        pred = p + grid * allowed * (base - p)
        np.testing.assert_allclose(
            oracle.support_floor(base, p, y, allowed),
            ((pred - y) ** 2).min(0).mean((1, 2)),
            atol=1e-14,
        )

    def test_fit_interior_empty_and_flat(self):
        base = np.full((1, 1, 4), 0.2)
        p = np.array([[[0.8, 0.8, 0.2, 0.2]]])
        y = np.array([[[1, 0, 1, 1]]])
        result, rates = oracle.phase_oracle(
            base, p, y, np.zeros_like(y), y.astype(bool) & (p == base)
        )
        np.testing.assert_allclose(result, [[[0.5, 0.5, 0.2, 0.2]]], atol=1e-12)
        self.assertEqual(rates["inspectionFault_temporary"], [0.0])
        self.assertEqual(rates["stableOrBefore_persistent"], [0.0])
