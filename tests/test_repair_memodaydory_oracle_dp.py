"""Fabricated action menus for the exact per-group oracle."""

import itertools
import json
import unittest

import numpy as np
from rtm_repair_memodaydory_oracle_dp import solve


def _brute(options, full, omitted):
    n, g, a, _ = options.shape
    best = -1
    max_gaps = [None] * n
    costs = []
    wins = []
    for plan in itertools.product(range(a), repeat=n * g):
        hits = [0] * n
        cost = 0
        for i, action in enumerate(plan):
            s, k = divmod(i, g)
            x, p = options[s, k, action]
            hits[s] += int(x)
            cost += int(p)
        gaps = [sum(hits[:s] + hits[s + 1 :]) - int(omitted[s]) for s in range(n)]
        best = max(best, sum(hits))
        for s, gap in enumerate(gaps):
            if max_gaps[s] is None or gap > max_gaps[s]:
                max_gaps[s] = gap
        costs.append(cost)
        if sum(hits) > int(full) and all(x > 0 for x in gaps):
            wins.append(cost)
    return {
        "bestHits": best,
        "bestOmissionGaps": max_gaps,
        "minimumPending": min(costs),
        "minimumPendingForWin": min(wins, default=None),
        "possible": bool(wins),
    }


class TestOracle(unittest.TestCase):
    def test_brute_force(self):
        rng = np.random.default_rng(3645)
        for n, g, a in ((1, 2, 2), (2, 2, 3), (3, 2, 3), (4, 2, 2), (3, 3, 1)):
            for _ in range(12):
                options = rng.integers(0, 5, (n, g, a, 2))
                full = rng.integers(0, 4 * n * g + 1)
                omitted = rng.integers(0, 4 * (n - 1) * g + 1, n)
                result = solve(options, full, omitted)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result, _brute(options, full, omitted))

    def test_same_total_with_different_allocations(self):
        # Cheapest 4 hits (3+1) fail after dropping the first scenario.
        # A 2+2 allocation at the same total wins for less than 3+2.
        options = np.array([[[[2, 0], [3, 1], [2, 1]]], [[[1, 0], [2, 3], [2, 2]]]])
        self.assertEqual(
            solve(options, 3, np.array([1, 1])),
            {
                "bestHits": 5,
                "bestOmissionGaps": [1, 2],
                "minimumPending": 0,
                "minimumPendingForWin": 2,
                "possible": True,
            },
        )

    def test_strict_ties_and_zero_cost_win(self):
        options = np.array([[[[2, 0]]], [[[1, 0]]]])
        for full, omitted in ((3, [0, 0]), (2, [1, 1]), (2, [0, 2])):
            result = solve(options, full, np.array(omitted))
            self.assertFalse(result["possible"])
            self.assertIsNone(result["minimumPendingForWin"])
        result = solve(options, 2, np.array([0, 1]))
        self.assertTrue(result["possible"])
        self.assertEqual(result["minimumPendingForWin"], 0)

    def test_unsigned_counts_use_signed_gaps_and_wide_sums(self):
        large = 2**63
        options = np.full((2, 1, 1, 2), large, dtype=np.uint64)
        for thresholds in ([0, 0], [large + 3, large - 1]):
            omitted = np.array(thresholds, dtype=np.uint64)
            result = solve(options, np.uint64(large), omitted)
            self.assertEqual(result, _brute(options, large, omitted))
            json.dumps(result, allow_nan=False)

    def test_invalid_inputs(self):
        options = np.ones((2, 1, 1, 2), dtype=np.int64)
        omitted = np.zeros(2, dtype=np.int64)
        for bad in (
            options.astype(float),
            options[..., 0],
            options[:0],
            options[:, :0],
            options[:, :, :0],
            -options,
            options[..., :1],
        ):
            with self.assertRaises(ValueError):
                solve(bad, 0, omitted)
        for full in (True, 1.0, -1):
            with self.assertRaises(ValueError):
                solve(options, full, omitted)
        for bad in (omitted.astype(float), omitted[:, None], omitted - 1, omitted[:1]):
            with self.assertRaises(ValueError):
                solve(options, 0, bad)


if __name__ == "__main__":
    unittest.main()
