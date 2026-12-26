"""Synthetic held-out scoring checks for selective transfer of diagnostic logs."""

import unittest

import numpy as np
import rtm_failure_log_transfer_score as score

BITS = np.array(((0, 0), (1, 0), (1, 1)), dtype=np.uint8)


def _observations(actions):
    targets = np.broadcast_to(BITS, (*actions.shape, 3, 2)).copy()
    answers = np.full((*actions.shape, 3), 2, dtype=np.uint8)
    for k in (1, 2):
        answers[actions == k] = targets[actions == k, :, k - 1]
    return answers, targets


def _loss(law, forecast, actions, observed, targets, buy):
    """Enumerate each ground truth and update only from that item's reply."""
    result = []
    for b in range(len(buy)):
        total = 0.04 * buy[b]
        for i, action in enumerate(actions[b]):
            if action:
                total += 0.04
            for truth, weight in enumerate(law[b, i]):
                compatible = observed[b, i] == observed[b, i, truth]
                prediction = np.average(
                    targets[b, i, compatible],
                    axis=0,
                    weights=forecast[b, i, compatible],
                )
                total += weight * np.mean((prediction - targets[b, i, truth]) ** 2)
        result.append(total / 8)
    return np.array(result)


class TransferScoring(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(133)
        self.actions = np.arange(40, dtype=np.uint8).reshape(5, 8) % 3
        self.answers, self.targets = _observations(self.actions)
        self.buy = np.array([True, False, False, True, True])
        self.law = rng.dirichlet([0.6, 0.8, 2.0], size=(5, 8))
        self.forecast = rng.dirichlet([1.9, 0.6, 0.7], size=(5, 8))

    def test_ground_truth_weights_differ_from_forecast(self):
        args = (self.law, self.forecast, self.actions, self.answers, self.targets)
        actual = score.integrate(*args, self.buy)
        self.assertEqual(actual.shape, (5,))
        np.testing.assert_allclose(actual, _loss(*args, self.buy), rtol=0, atol=1e-12)
        free = score.integrate(*args, np.zeros_like(self.buy))
        np.testing.assert_allclose(
            actual - free, 0.04 * self.buy / 8, rtol=0, atol=1e-12
        )

    def test_past_or_current_check_charged_once(self):
        # Only the unresolved bit can have squared error after a paid answer.
        actions = np.repeat(np.arange(3, dtype=np.uint8), 8).reshape(3, 8)
        law = np.full((3, 8, 3), 1 / 3)
        actual = score.integrate(
            law, law, actions, *_observations(actions), np.zeros(3, bool)
        )
        np.testing.assert_allclose(
            actual, [2 / 9, 0.04 + 1 / 12, 0.04 + 1 / 12], rtol=0, atol=1e-12
        )

    def test_unpaid_or_invalid_evidence(self):
        for index, wrong in ((0, 0), (0, 1), (1, 2), (2, 3)):
            with self.subTest(action=index, wrong=wrong):
                answers = self.answers.copy()
                answers[0, index, 1] = wrong
                with self.assertRaises(ValueError):
                    score.integrate(
                        self.law,
                        self.forecast,
                        self.actions,
                        answers,
                        self.targets,
                        self.buy,
                    )


class TransferCriteria(unittest.TestCase):
    def test_paired_se_and_all_controls(self):
        rng = np.random.default_rng(141)
        primary = rng.uniform(0.03, 0.2, (2, 1, 8192))
        loss = np.repeat(primary, 13, axis=1)
        loss[:, 1:] += rng.uniform(0.001, 0.003, (2, 12, 8192))
        loss[1, 12] = primary[1, 0] + 0.000099
        result = score.analyze(loss)
        paired = loss[:, 1:] - primary
        np.testing.assert_allclose(result["gain"], paired.mean(-1), rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            result["se"], paired.std(-1, ddof=1) / np.sqrt(8192), rtol=0, atol=1e-14
        )
        np.testing.assert_array_equal(result["passed"], [True, False])

    def test_inclusive_gain_and_strict_confidence_bound(self):
        loss = np.zeros((2, 13, 8192))
        loss[:, 1:] = 0.002
        # Sixteen evenly spaced contributions give exactly the gain threshold.
        loss[0, 1] = 0
        loss[0, 1, ::512] = 0.0001 * 512
        # A paired difference with mean 3u and sample SE u, using only dyadics.
        # 4096 + 3*(1 + 4 + ... + 1024) = 8191.
        unit = 2.0**-14
        amplitudes = 64 * np.array([64] + [1, 2, 4, 8, 16, 32] * 3)
        residuals = np.r_[amplitudes, -amplitudes]
        loss[1] += 0.5
        loss[1, 4] = 0.5 + 3 * unit
        loss[1, 4, : len(residuals)] += unit * residuals
        result = score.analyze(loss)
        self.assertEqual(np.asarray(result["gain"])[0, 0], 0.0001)
        self.assertEqual(np.asarray(result["gain"])[1, 3], 3 * unit)
        self.assertAlmostEqual(np.asarray(result["se"])[1, 3], unit, delta=1e-15)
        np.testing.assert_array_equal(result["passed"], [True, False])
        loss[1, 4] += 2.0**-24
        np.testing.assert_array_equal(score.analyze(loss)["passed"], [True, True])
