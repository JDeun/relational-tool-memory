"""Synthetic replay and paired environment tests for R6866–R6867."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_poolrisk_decision as decision
import rtm_repair_poolrisk_score as score


class ResponseReplay(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(735)
        self.data = {
            "start": rng.integers(4, size=(2, 3, 24), dtype=np.uint8),
            "family": rng.integers(6, size=(2, 3, 24)),
        }
        self.probe = rng.integers(2, size=(2, 3, 2, 8), dtype=np.uint8)
        self.pred = rng.integers(2, size=(2, 3, 2, 9, 8, 2), dtype=np.uint8)
        self.law = rng.dirichlet(np.ones(4), size=(2, 3, 8))
        self.risk = np.array(
            [
                [[0, 0.75, 1], [0.2, 0.3, 0.8], [0.63, 0.01, 0.37]],
                [[1, 0.4, 0], [0.7, 0.82, 0.3], [0.05, 0.25, 0.95]],
            ]
        )
        self.table = np.arange(6 * 2 * 4 * 2).reshape(6, 2, 4, 2).astype(str)

    def replay(self):
        return score.measure(
            self.data, self.probe, self.pred, self.law, self.risk, self.table
        )

    def test_all_probe_outcomes_and_hidden_states_by_scalar_enumeration(self):
        actual, error = self.replay()
        self.assertLessEqual(error, 1e-12)
        expected = np.zeros((2, 3, 3, 2, 9, 8))
        for i, j, c, m, k, t in np.ndindex(expected.shape):
            axis = int(self.probe[i, j, m, t])
            r = self.risk[i, j, c]
            for state, mass in enumerate(self.law[i, j, t]):
                for change, weight in enumerate((1 - r, r / 2, r / 2)):
                    code = state ^ change
                    bits = (code // 2, code % 2)
                    prediction = self.pred[i, j, m, k, t, bits[axis]]
                    if prediction == bits[1 - axis]:
                        expected[i, j, c, m, k, t] += mass * weight
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_opposite_risk_reverses_copy_and_invert_accuracy(self):
        self.law[:] = [0.3, 0, 0, 0.7]
        self.pred[..., 0, :, :] = [0, 1]
        self.pred[..., 1, :, :] = [1, 0]
        value, _ = self.replay()
        np.testing.assert_allclose(
            value[..., 0, :],
            np.broadcast_to(1 - self.risk[..., None, None], value[..., 0, :].shape),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            value[:, :, 0, :, 0, :], value[:, :, 2, :, 1, :], atol=1e-12
        )
        np.testing.assert_allclose(value[..., 0, :] + value[..., 1, :], 1, atol=1e-12)

    def test_report_splits_corrupted_predictions_from_eight_methods(self):
        expected, _ = self.replay()
        policy = {
            "restored": True,
            "probe": self.probe,
            "answers": self.pred[:, :, :, :8],
            "wrongAnswers": self.pred[:, :, :, 8],
        }
        fake = {"truth": self.law, "rho": self.risk}
        pins = {6851: "library", 6862: "data", 6864: score.LOCK, 6865: "verify"}
        with (
            patch.object(score, "PINS", pins),
            patch.object(
                score.io,
                "load",
                side_effect=[
                    policy,
                    {"passed": True},
                    self.data,
                    {"table": self.table},
                ],
            ),
            patch.object(score.src, "generate", return_value=(self.data, fake)),
            patch.object(score.src.tools, "library", return_value=(None, self.table)),
        ):
            meta, result = score.report()
        self.assertEqual(meta["freeze"], score.LOCK)
        np.testing.assert_array_equal(result["rate"], expected[..., :8, :])
        np.testing.assert_array_equal(result["wrong"], expected[..., 8, :])

    def test_reject_ambiguous_outputs_and_invalid_observations(self):
        self.probe.flat[0] = 2
        with self.assertRaises(ValueError):
            self.replay()
        self.probe.flat[0] = 0
        self.table[4, 1, 2, 1] = self.table[4, 1, 2, 0]
        with self.assertRaises(ValueError):
            self.replay()


class TransferDecision(unittest.TestCase):
    def setUp(self):
        self.rate = np.empty((2, 256, 3, 2, 8, 8))
        self.rate[:] = np.array([0.60, 0.57, 0.595, 0.55, 0.54, 0.59, 0.56, 0.52])[
            :, None
        ]
        self.score = {
            "rate": self.rate,
            "maxError": 0.0,
            "risk": np.full((2, 256, 3), 0.5),
            "wrong": np.full((2, 256, 3, 2, 8), 0.2),
        }
        self.policy = {"restored": True, "rho": np.full((2, 256, 3), 0.25)}

    def test_exact_thresholds_opposite_guard_and_single_model_failure(self):
        self.rate[:, :, 1:, :, 6, :] = 0.61
        result = decision.evaluate(self.score, self.policy)
        self.assertTrue(result["transferable"])
        np.testing.assert_array_equal(
            result["fixed"], np.tile([[5, 5], [6, 6], [6, 6]], (2, 1, 1))
        )
        self.assertTrue((result["budget"] == 2).all())
        np.testing.assert_allclose(result["mae"], 0.25)
        np.testing.assert_allclose(result["wrong"], 0.2)
        self.rate[1, :, 2, 0, 6, :] = 0.611
        self.rate[0, :, 0, 1, 2, :] = 0.596
        result = decision.evaluate(self.score, self.policy)
        self.assertFalse(result["transferable"])
        np.testing.assert_array_equal(result["screen"], [True, False])
        np.testing.assert_array_equal(np.argwhere(~result["guard"]), [[1, 1, 0]])
        np.testing.assert_array_equal(np.argwhere(~result["passed"]), [[1, 0, 1]])

    def test_paired_bootstrap_reselects_best_control_per_draw(self):
        # The two fixed controls tie in the full dataset. Resampling favors
        # whichever one does better on the more frequent environment type.
        sign = np.repeat([1.0, -1.0], 128)
        self.rate[:, :, 0, 0, 3:, :] = 0.3
        self.rate[:, :, 0, 0, 3, :] = 0.58 + 0.30 * sign[:, None]
        self.rate[:, :, 0, 0, 4, :] = 0.58 - 0.30 * sign[:, None]
        self.rate += 0.04 * sign[None, :, None, None, None, None]
        out = decision.evaluate(self.score, self.policy)
        draws = np.random.default_rng(686203).multinomial(
            256, np.full(256, 1 / 256), size=(2, 10000)
        )
        balance = draws[..., :128].sum(-1) / 128 - 1
        expected = np.quantile(0.02 - 0.3 * abs(balance), [0.025, 0.975], axis=1)
        np.testing.assert_allclose(
            out["interval"][:, 0, :, 0, 0], expected, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(out["gap"][0, :, 0, 0], 0.02)
        self.assertFalse(out["passed"][0, :, 0].any())
        self.assertTrue(out["passed"][0, :, 1].all())

    def test_replay_failure_stops_decision(self):
        with self.assertRaises(ValueError):
            decision.evaluate(self.score, {**self.policy, "restored": False})
        with self.assertRaises(ValueError):
            decision.evaluate({**self.score, "maxError": 2e-12}, self.policy)
        with self.assertRaises(ValueError):
            decision.evaluate({**self.score, "maxError": np.nan}, self.policy)
        self.rate.flat[-1] = np.nan
        with self.assertRaises(ValueError):
            decision.evaluate(self.score, self.policy)
