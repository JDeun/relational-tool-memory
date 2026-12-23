"""Enumerate all 324 distinct two-question trees on small synthetic panels."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaypair_plan import plan
from rtm_repair_memodaytree_plan import solve


def fixture(n):
    rng = np.random.default_rng(1009)
    return (
        rng.integers(4, size=(n, 4, 8), dtype=np.int8),
        rng.integers(4, size=(n, 8), dtype=np.int8),
        rng.integers(4, 8, size=n),
        rng.integers(4, size=(n, 4, 4, 4, 4, 3), dtype=np.uint8),
    )


def brute_force(a, h, item, pred, first, second):
    worlds = []
    vote = np.zeros((4, 4, 4, 4, 4), dtype=np.int64)
    for old, new, keep in product(range(4), range(4), range(2)):
        day = a[new].copy()
        weight = 3 if old == new else 1
        for sku in range(8):
            if a[old, sku] == h[sku]:
                weight *= 9
            elif keep:
                day[sku] = h[sku]
        worlds.append((day, weight))
        for i, j in product(range(4), repeat=2):
            vote[i, day[i], j, day[j], day[item]] += weight
    best = vote.argmax(axis=-1)
    total = sum(w for _, w in worlds)
    greedy = 0
    for day, weight in worlds:
        r = day[first]
        j = second[r]
        if best[first, r, j, day[j]] == day[item]:
            greedy += weight
    options = []
    for i in range(4):
        for policy in product([j for j in range(4) if i != j], repeat=4):
            hits = np.zeros(4, dtype=np.int64)
            for day, weight in worlds:
                r = day[i]
                j = policy[r]
                s = day[j]
                hits[0] += weight * int(best[i, r, j, s] == day[item])
                hits[1:] += weight * (pred[i, r, j, s] == day[item])
            options.append((i, policy, hits))
    # First maximizer of the lexicographic enumeration resolves every tie.
    chosen = [max(options, key=lambda row: row[2][k]) for k in range(4)]
    return {
        "total": total,
        "best": best,
        "first": [first] + [row[0] for row in chosen],
        "second": [list(second)] + [list(row[1]) for row in chosen],
        "value": np.array([greedy] + [row[2][k] for k, row in enumerate(chosen)])
        / total,
    }


class DayTreePlan(unittest.TestCase):
    def test_all_worlds_and_all_trees(self):
        a, h, item, pred = fixture(5)
        item[:4] = [4, 5, 6, 7]
        result = solve(a, h, item, pred)
        greedy = plan(a, h)
        for i in range(len(a)):
            expected = brute_force(
                a[i], h[i], item[i], pred[i], greedy["first"][i], greedy["second"][i]
            )
            for key in expected:
                np.testing.assert_array_equal(result[key][i], expected[key])
        self.assertTrue((result["value"] <= result["value"][:, 1:2]).all())
        self.assertTrue((result["first"][..., None] != result["second"]).all())

    def test_maximum_total_weight_and_zero_mass_ties(self):
        a = np.full((1, 4, 8), 3)
        h = np.full((1, 8), 3)
        pred = np.zeros((1, 4, 4, 4, 4, 3), dtype=np.int8)
        pred[..., 0] = 3
        out = solve(a, h, [7], pred)
        self.assertEqual(out["total"].dtype, np.int64)
        np.testing.assert_array_equal(out["total"], [48 * 9**8])
        np.testing.assert_array_equal(out["value"], [[1, 1, 1, 0, 0]])
        np.testing.assert_array_equal(out["first"], 0)
        np.testing.assert_array_equal(out["second"], 1)
        np.testing.assert_array_equal(out["best"][:, :, 3, :, 3], 3)
        np.testing.assert_array_equal(out["best"][:, :, :3], 0)
        np.testing.assert_array_equal(out["best"][..., :3], 0)

    def test_frozen_bayes_actions_recover_optimum_across_chunks(self):
        a, h, item, pred = fixture(265)
        first = solve(a, h, item, pred)
        pred[..., 2] = first["best"]
        rebuilt = solve(a, h, item, pred)
        for k in ("first", "second", "value"):
            np.testing.assert_array_equal(rebuilt[k][:, 4], first[k][:, 1])
            np.testing.assert_array_equal(rebuilt[k][:, :4], first[k][:, :4])
        for i in (0, 127, 128, 264):
            alone = solve(a[i : i + 1], h[i : i + 1], item[i : i + 1], pred[i : i + 1])
            for k in rebuilt:
                np.testing.assert_array_equal(alone[k][0], rebuilt[k][i])

    def test_invalid_arrays(self):
        a, h, item, pred = fixture(2)
        for bad in (item.astype(float), [4, 8], [3, 4]):
            with self.assertRaises(ValueError):
                solve(a, h, bad, pred)
        for invalid in (pred[0], pred[..., :2], pred.astype(bool), pred + 4):
            with self.assertRaises(ValueError):
                solve(a, h, item, invalid)
