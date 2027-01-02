"""Deterministic probability checks for the explicit Bayesian controls."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from rtm_change_filter import Filter, _model


class ChangeFilterTest(unittest.TestCase):
    def test_stochastic_transitions_and_persistent_type(self):
        for mode in ("independent", "mixture"):
            rates, kernel, prior = _model(mode)
            self.assertEqual(rates.shape, (len(prior), 3))
            self.assertTrue((kernel >= 0).all())
            assert_allclose(kernel.sum(axis=1), 1, rtol=0, atol=2e-15)
            assert_allclose(prior @ kernel, prior, rtol=0, atol=2e-15)
        # From (.15, .15, .15), in local mode a two-arm jump is impossible.
        self.assertAlmostEqual(kernel[0, 0], 0.96)
        self.assertAlmostEqual(kernel[0, 1], 0.06 / 9)
        self.assertEqual(kernel[0, 4], 0)
        self.assertAlmostEqual(kernel[27, 31], 0.035 / 27)
        self.assertAlmostEqual(kernel[54, 55], 0.035 / 6)
        for sl in (slice(27), slice(27, 54), slice(54, 60)):
            assert_allclose(kernel[sl, sl].sum(axis=1), 1)
            self.assertAlmostEqual(prior[sl].sum(), 1 / 3)

    def test_predict_then_transition_and_first_actions(self):
        # Conditioning on success adds Var(rate) / E[rate] to the pulled arm.
        delta = 49 / 300
        for mode in ("independent", "mixture"):
            model = Filter(2, mode)
            self.assertEqual(model.mean().dtype, np.float64)
            assert_array_equal(model.mean(), np.full((2, 3), 0.5))
            assert_array_equal(model.choose(), [0, 0])
            model.record(np.array([0, 0]), np.array([1, 0]))
            # In a permutation, each peer absorbs half the opposite shift.
            # Only 1/3 of the prior has this constraint.
            peer = -delta * 0.965 / 6 if mode == "mixture" else 0
            shift = np.array([0.97 * delta, peer, peer])
            assert_allclose(
                model.mean(), [0.5 + shift, 0.5 - shift], rtol=0, atol=1e-14
            )
            assert_array_equal(model.choose(), [0, 1])

    def test_joint_update_changes_type_odds(self):
        model = Filter(1, "mixture")
        model.record([0], [1])
        model.record([1], [1])
        # A pair of successes on distinct tools is less likely in the
        # balanced family. Its centered cross moment is -variance / 2.
        var, keep = 49 / 600, 0.965
        evidence = 0.75 - 0.5 * keep * var
        type_weight = (0.25 - 0.5 * keep * var) / evidence
        self.assertAlmostEqual(model._belief[0, 54:].sum(), type_weight)
        # The centered third product vanishes for every permutation.
        third = 0.5 - 0.25 * var * keep * (1 + keep) / evidence
        self.assertAlmostEqual(model.mean()[0, 2], third)

    def test_discount_and_time_since_play(self):
        model = Filter(2, "independent")
        model.record([0, 1], [1, 1])
        model.record([1, 1], [0, 0])
        assert_allclose(model._n, [[0.975, 1, 0], [0, 1.975, 0]])
        assert_array_equal(model._age, [[1, 0, 2], [2, 0, 2]])
        # A later observation of a different tool contributes no evidence.
        self.assertAlmostEqual(model.mean()[0, 0], 0.5 + 0.97**2 * 49 / 300)
        self.assertAlmostEqual(model.mean()[1, 0], 0.5)

    def test_world_isolation_and_readout(self):
        batch = Filter(2, "mixture")
        alone = Filter(1, "mixture")
        for arm, reward in [(2, 1), (1, 0), (0, 0), (2, 1)]:
            batch.record([arm, 0], [reward, 1 - reward])
            alone.record([arm], [reward])
            assert_allclose(batch.mean()[0], alone.mean()[0], rtol=0, atol=2e-14)
            self.assertEqual(batch.choose()[0], alone.choose()[0])
        batch.mean()[:] = 0
        self.assertTrue(np.all(batch.mean() > 0))

    def test_invalid_observations_are_atomic(self):
        model = Filter(2, "mixture")
        for inputs in [
            ([0], [1]),
            ([1, 2], [0, 2]),
            ([-1, 0], [0, 0]),
            ([0.5, 1], [1, 0]),
        ]:
            with self.assertRaises(ValueError):
                model.record(*inputs)
        assert_array_equal(model.mean(), np.full((2, 3), 0.5))
        assert_array_equal(model._age, np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            Filter(1, "unknown")
