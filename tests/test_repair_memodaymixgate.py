"""Synthetic checks for mixing before or after a source-dependent value path."""

import unittest

import numpy as np
from rtm_repair_memodaymixgate_measure import schedule
from rtm_repair_memodaymixgate_score import grade

eq = np.testing.assert_array_equal


def fixture():
    points, order = schedule()
    # The first and second languages at each site have distinct scores.
    base = np.zeros((4, 2, 32, 8))
    values = np.arange(1, 257).reshape(32, 8)
    base[0] = np.stack((values, -values))
    base[2] = np.stack((-2 * values, 6 * values))
    p = np.zeros((64, 4, 64, 2, 32))
    scores = np.empty((24, 5, 2, 64, 4))
    for i, (history, regime, world) in enumerate(points):
        for site in range(32):
            prob = (0, 1, 0.25, 0.5)[(i + site) % 4]
            p[history, regime, world, 1, site] = prob
            # Deliberately use a different probability for the eight-site policy.
            p[history, regime, world, 0, site] = 1 - prob
            scale = values[site].reshape(2, 4)
            span = slice(2 * site, 2 * site + 2)
            scores[i, :3, 0, span] = (1 - 2 * prob) * scale
            scores[i, :3, 1, span] = (2 * prob - 1) * scale
            scores[i, 3:, 0, span] = (-2 + 8 * prob) * scale
            scores[i, 3:, 1, span] = (6 - 8 * prob) * scale
    wall = np.tile([8, 10, 11, 3, 4], (24, 1)) * 1_000_000
    return (
        {
            "points": points,
            "order": order,
            "scores": scores,
            "wall": wall,
            "cpu": wall * 2,
        },
        base,
        p,
    )


class MixGateTest(unittest.TestCase):
    def test_plan_selects_independent_histories_and_all_paths(self):
        points, order = schedule()
        self.assertEqual(points.shape, (24, 3))
        self.assertEqual(len(np.unique(points[:, 0])), 24)
        self.assertTrue(((points[:, [0, 2]] >= 0) & (points[:, [0, 2]] < 64)).all())
        eq(points[:, 1], np.arange(24) % 4)
        eq(np.sort(order, axis=1), np.tile(np.arange(5), (24, 1)))
        second_points, second_order = schedule()
        eq(points, second_points)
        eq(order, second_order)

    def test_exact_endpoints_and_fractional_weights(self):
        result = grade(*fixture())
        eq(result["maxError"], np.zeros(5))
        eq(result["mismatch"], np.zeros(5))
        eq(result["valid"], [True, True])
        self.assertFalse(result["control"])
        eq(result["faster"], [True, True])
        np.testing.assert_allclose(result["ci"], [[0.2, 0.2], [0.25, 0.25]])
        eq(result["wallMs"], [8, 10, 11, 3, 4])
        eq(result["cpuMs"], 2 * result["wallMs"])
        eq(result["p95Ms"], result["wallMs"])

    def test_early_normalization_is_a_separate_negative_control(self):
        raw, base, p = fixture()
        # At equal weights, normalizing the average of +1 and -3 yields -1,
        # whereas averaging their two normalized values yields zero.
        raw["scores"][3, 2, 0, 0, 0] = -1
        result = grade(raw, base, p)
        self.assertTrue(result["control"])
        eq(result["maxError"], [0, 0, 1, 0, 0])
        eq(result["mismatch"], [0, 0, 0, 0, 0])
        eq(result["faster"], [True, True])

    def test_one_decision_mismatch_below_tolerance_disqualifies_its_pair(self):
        for arm in (0, 1, 3, 4):
            with self.subTest(arm=arm):
                raw, base, p = fixture()
                case = 3 if arm < 2 else 2
                self.assertEqual(raw["scores"][case, arm, 0, 0, 0], 0)
                raw["scores"][case, arm, 0, 0, 0] = 1e-8
                result = grade(raw, base, p)
                self.assertEqual(result["mismatch"][arm], 1)
                self.assertLess(result["maxError"][arm], 1e-4)
                eq(result["valid"], [arm > 2, arm < 2])
                eq(result["faster"], result["valid"])

    def test_score_deviation_alone_can_disqualify_a_pair(self):
        raw, base, p = fixture()
        raw["scores"][3, 0, 0, 0, 0] = -1e-4
        raw["scores"][2, 4, 0, 0, 0] = -1.01e-4
        result = grade(raw, base, p)
        eq(result["mismatch"], 0)
        eq(result["valid"], [True, False])
        eq(result["faster"], [True, False])

    def test_ten_percent_is_inclusive(self):
        raw, base, p = fixture()
        raw["wall"][:, 0] = 9_000_000
        raw["wall"][:, 3] = 3_600_001
        result = grade(raw, base, p)
        self.assertTrue((result["ci"][:, 0] > 0).all())
        eq(result["faster"], [True, False])

    def test_one_very_slow_pair_cannot_secure_the_interval(self):
        raw, base, p = fixture()
        raw["wall"][:, 0] = raw["wall"][:, 1]
        raw["wall"][0, 1] += 60_000_000
        result = grade(raw, base, p)
        self.assertAlmostEqual(result["saving"][0], 0.2)
        self.assertEqual(result["ci"][0, 0], 0)
        eq(result["faster"], [False, True])
