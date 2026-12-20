"""Exhaustive synthetic checks of ordered audits and the unseen transition."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_reliance_filter as f


def _words(length):
    return np.array(
        [[int(c) for c in bin(i)[2:].zfill(length)] for i in range(2**length)]
    )


def _enumerate():
    # Sum over all 512 latent paths explicitly for each observed word.
    hidden = _words(9)
    changes = hidden[:, 1:] != hidden[:, :-1]
    rates = np.where(hidden, 4 / 5, 1 / 50)
    likelihood = np.ones((256, 512))
    for i, error in enumerate(_words(8).T):
        likelihood *= np.where(error[:, None], rates[:, i], 1 - rates[:, i])
    report = np.column_stack([1 - rates[:, 8], rates[:, 8]])
    totals = []
    for h, final in ((0, 0), (1 / 8, 1 / 8), (0.3, 0.3), (1 / 8, 0.5), (1 / 8, 1)):
        switch = np.array([h] * 7 + [final])
        weight = 0.5 * np.where(changes, switch, 1 - switch).prod(axis=1)
        totals.append(likelihood @ (weight[:, None] * report))
    return np.stack(totals)


class RelianceFilter(unittest.TestCase):
    def test_all_history_and_report_masses(self):
        actual = f.worlds()["mass"]
        self.assertEqual(actual.shape, (5, 256, 2))
        self.assertEqual(actual.dtype, np.float64)
        self.assertTrue((actual > 0).all())
        np.testing.assert_allclose(actual, _enumerate(), atol=0, rtol=2e-14)
        np.testing.assert_allclose(actual.sum(axis=(1, 2)), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(actual[:, :, 1].sum(axis=1), 0.41)

    def test_forecasts_do_not_consult_evaluation_law(self):
        with patch.object(f, "worlds", side_effect=AssertionError("World leakage")):
            values = f.policies()
        history = _words(8)
        np.testing.assert_array_equal(values["history"], history)
        observed = values["estimate"]
        self.assertEqual(observed.shape, (7, 256))
        self.assertTrue(((observed >= 0) & (observed <= 1)).all())
        trained = _enumerate()[1]
        expected = trained[:, 1] / trained.sum(axis=1)
        np.testing.assert_allclose(observed[0], expected, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(observed[1], 0.41)
        np.testing.assert_allclose(observed[2], (history.sum(axis=1) + 1) / 10)
        np.testing.assert_allclose(observed[3], (history[:, 6] + history[:, 7] + 1) / 4)
        # Multiplication by 128 makes the oldest weight 1 and newest 128.
        sums = history @ (1 << np.arange(8))
        np.testing.assert_allclose(observed[4], (128 + sums) / (256 + 255))
        np.testing.assert_array_equal(observed[5], 0)
        np.testing.assert_array_equal(observed[6], 0.5)
        self.assertGreater(observed[0, 1], observed[0, 128])
        self.assertGreater(observed[0, -1], 0.5)

    def test_final_reset_erases_all_predictive_value_of_history(self):
        trained, reset, reversal = f.worlds()["mass"][[1, 3, 4]]
        history = trained.sum(axis=1)
        for world in (reset, reversal):
            np.testing.assert_allclose(world.sum(axis=1), history, rtol=1e-14, atol=0)
        np.testing.assert_allclose(reset[:, 1] / history, 0.41, atol=1e-15, rtol=0)
        estimates = f.policies()["estimate"]

        def risk(world):
            return estimates**2 @ world[:, 0] + (1 - estimates) ** 2 @ world[:, 1]

        # The fixed prior attains the irreducible Brier risk after reset.
        # Every deviation costs its squared distance from the prior.
        extra = (estimates - 0.41) ** 2 @ history
        np.testing.assert_allclose(risk(reset), 0.41 * 0.59 + extra, rtol=1e-14, atol=0)
        self.assertEqual(np.argmin(risk(reset)), 1)
        self.assertEqual(np.argmin(risk(trained)), 0)
        self.assertGreater(risk(reset)[0], risk(reset)[1])
        self.assertGreater(risk(reversal)[0], risk(reset)[0])
        np.testing.assert_allclose(
            reversal[:, 1] / history - 0.41, -(estimates[0] - 0.41) / 0.75, atol=1e-14
        )
