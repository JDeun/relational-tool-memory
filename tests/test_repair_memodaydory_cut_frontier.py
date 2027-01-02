"""Exhaustive checks on invented early scores and unequal row prices."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_cut_frontier import frontier


def _enumerate(score, fallback, truth, costs, goal_hits, goal_work):
    # Construct complete masks at observed thresholds, then explicitly add
    # the all-fallback policy. Test dominance pairwise, without a sweep.
    masks = {tuple((abs(score) >= threshold).flat) for threshold in abs(score).flat}
    masks.add((False,) * score.size)
    points = set()
    for mask in masks:
        early = np.array(mask).reshape(score.shape)
        hits = int(np.count_nonzero(np.where(early, score > 0, fallback) == truth))
        work = sum(int(cost) for cost in costs[~early])
        points.add((hits, work))
    keep = [
        [h, w]
        for h, w in points
        if not any(i >= h and p <= w and (h, w) != (i, p) for i, p in points)
    ]
    return {
        "reachable": any(h >= goal_hits and w <= goal_work for h, w in points),
        "minWorkAtHits": min((w for h, w in points if h >= goal_hits), default=None),
        "maxHitsAtWork": max((h for h, w in points if w <= goal_work), default=None),
        "policies": len(masks),
        "pareto": sorted(keep, key=lambda point: point[1]),
    }


class CutFrontierTest(unittest.TestCase):
    def test_mixed_improvements_against_complete_masks(self):
        score = np.array(
            [
                [-4.0, 3.0, -2.0, 0.0, 0.5, -0.25, 4.0, -0.125],
                [0.0, 0.25, -3.0, 2.0, -4.0, 0.5, 3.0, -0.125],
                [-0.125, 0.125, -0.25, -0.5, -2.0, 3.0, -4.0, -0.0],
            ]
        )
        ids = np.arange(score.size).reshape(score.shape)
        fallback = ids % 3 == 0
        truth = ids % 5 <= 2
        costs = (ids % 7 + 1).astype(np.int16)
        args = score[:, ::-1], fallback[:, ::-1], truth[:, ::-1], costs[:, ::-1]
        for goal in (0, 9, 12, 14, 18, 25):
            for budget in (-1, 0, 20, 48, 100):
                result = frontier(*args, goal, budget)
                self.assertEqual(result, _enumerate(*args, goal, budget))
                json.dumps(result, allow_nan=False)

    def test_shared_ties_cannot_be_split_across_scenarios(self):
        score = np.ones((2, 8), float)
        score[1] *= -1
        truth = np.zeros_like(score, bool)
        fallback = ~(score > 0)
        costs = np.ones_like(score, np.int64)
        costs[1] = 7
        result = frontier(score, fallback, truth, costs, 9, 8)
        self.assertEqual(
            result,
            {
                "reachable": False,
                "minWorkAtHits": None,
                "maxHitsAtWork": 8,
                "policies": 2,
                "pareto": [[8, 0]],
            },
        )

    def test_signed_zero_adjacent_values_and_largest_float(self):
        high = np.finfo(float).max
        low = np.finfo(float).smallest_subnormal
        above = np.nextafter(1.0, 2.0)
        score = np.array([[0.0, -0.0, low, -low, 1.0, -above, high, -high]])
        truth = np.array([[True, True, False, True, False, True, False, True]])
        costs = np.ones((1, 8), np.int64)
        result = frontier(score, truth, truth, costs, 8, 8)
        self.assertEqual(result["policies"], 6)
        self.assertEqual(result["pareto"], [[i, i] for i in (0, 2, 4, 5, 6, 8)])
        self.assertTrue(result["reachable"])
        self.assertEqual(result["minWorkAtHits"], 8)
        self.assertFalse(frontier(score, truth, truth, costs, 8, 7)["reachable"])

    def test_large_costs_and_zero_work(self):
        score = np.zeros((1, 8))
        truth = np.ones((1, 8), bool)
        price = 2**64 - 1
        costs = np.full((1, 8), price, np.uint64)
        result = frontier(score, truth, truth, costs, np.int64(1), 8 * price - 1)
        self.assertEqual(result["minWorkAtHits"], 8 * price)
        self.assertEqual(result["maxHitsAtWork"], 0)
        self.assertFalse(result["reachable"])
        self.assertTrue(frontier(score, truth, truth, costs, 8, 8 * price)["reachable"])
        self.assertTrue(frontier(score, truth, truth, costs, 0, 0)["reachable"])
        json.dumps(result, allow_nan=False)

    def test_malformed(self):
        score = np.zeros((1, 8), float)
        answer = score > 0
        costs = np.ones_like(score, dtype=int)
        args = score, answer, answer, costs, 8, 0
        for index, invalid in (
            (0, score.astype(np.float32)),
            (0, score[:0]),
            (0, score[:, :7]),
            (0, np.full_like(score, np.inf)),
            (0, np.full_like(score, np.nan)),
            (1, costs),
            (2, answer[:, 1:]),
            (3, answer),
            (3, score),
            (3, -costs),
            (3, costs * 0),
            (3, costs[0]),
            (4, True),
            (5, 0.5),
        ):
            bad = list(args)
            bad[index] = invalid
            with self.assertRaises(ValueError):
                frontier(*bad)


if __name__ == "__main__":
    unittest.main()
