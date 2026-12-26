"""Shrinkage controls for noisy relevance estimates."""

import unittest

import numpy as np
import rtm_repair_temper_verify as verify

score = verify.score
policy = score.policy


class TestTemper(unittest.TestCase):
    def test_optimum_and_extreme_cases(self):
        y = np.array([-1.0, 1.0, 1.0])
        for x, a in ((2 * y, 0.5), (-y, 0.0), (0.1 * y, 1.0), (np.zeros(3), 0.0)):
            estimate, loss = policy.scale.weight(x, y)
            self.assertAlmostEqual(estimate, a)
            self.assertLessEqual(loss[2], loss.min() + 1e-12)

    def test_only_conflict_is_changed(self):
        x = np.array([[0.2, 0.7], [0.2, -0.7], [-0.2, 0.7], [-0.2, -0.7]])
        u = {
            "margin": np.array([[[[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]]]]),
            "gate": np.ones(1),
            "pure": np.ones((1, 1, 2)),
            "old_pure": np.ones((1, 1, 2)),
        }
        decisions = policy.decide(u, x, 0.2, np.zeros(1))
        np.testing.assert_array_equal(decisions[0, 0, 0], [-1, 1, 1, -1])
        np.testing.assert_array_equal(decisions[0, 1, 0], [1, -1, -1, 1])
        np.testing.assert_array_equal(decisions[0, 2, 0], [-1, -1, -1, -1])

    def test_anchor_reads_no_test_or_past_rows(self):
        rng = np.random.default_rng(6479)
        sample = {k: rng.normal(size=(312, 6)) for k in policy.probe.FIELDS}
        coef = rng.normal(size=37)
        a = policy.anchor(sample, coef)
        for row in sample.values():
            row[:240] += 100
            row[264:] += 10
        np.testing.assert_array_equal(a, policy.anchor(sample, coef))

    def test_credit_reconstructs_average_with_empty_ties(self):
        corr = np.array([[1, 1, -1], [1, 0, -1]])
        gains = np.arange(2 * 2 * 3 * 2, dtype=float).reshape(2, 2, 3, 2)
        count, avg, weighted = verify.attribution(corr, gains)
        np.testing.assert_array_equal(count, [[2, 1, 0], [1, 1, 1]])
        np.testing.assert_allclose(weighted.sum(-1), gains.mean(-2))
        np.testing.assert_allclose(avg * count[:, None, None, :] / 3, weighted)

    def test_matched_controls_do_not_ignore_new_direct(self):
        rate = np.full((2, 2, 8, 2), 0.62)
        rate[:, :, 0] = 0.65
        old = {
            "baseline": np.full((2, 2, 2, 3), 0.6),
            "rate": np.full((2, 2, 43, 2), 0.64),
        }
        changes = np.zeros((2, 2, 2))
        self.assertTrue(score.gates(rate, old, changes)["adopt"].all())
        rate[1, 0, 4, 0] = 0.68
        changes[1, 0, 0] = 1
        np.testing.assert_array_equal(
            score.gates(rate, old, changes)["adopt"], [False, False, True]
        )
