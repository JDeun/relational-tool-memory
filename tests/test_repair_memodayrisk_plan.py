"""Brute-force checks of fixed-reader regret over four retention laws."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodayrisk_plan import _pick, robust
from rtm_repair_memodaytree_plan import solve


def _fixture(n):
    rng = np.random.default_rng(692)
    return (
        rng.integers(4, size=(n, 4, 8), dtype=np.int8),
        rng.integers(4, size=(n, 8), dtype=np.int8),
        4 + np.arange(n) % 4,
        rng.integers(4, size=(n, 4, 4, 4, 4, 3), dtype=np.uint8),
    )


def _decode(number):
    first, remainder = divmod(number, 81)
    follow = []
    for power in (27, 9, 3, 1):
        digit, remainder = divmod(remainder, power)
        follow.append(digit + int(digit >= first))
    return first, follow


def _enumerate(a, h, item, pred):
    votes = np.zeros((4, 4, 4, 4, 4), dtype=np.int64)
    worlds = []
    for old, now, retain in product(range(4), range(4), (False, True)):
        days = a[now].copy()
        base = 3 if old == now else 1
        for sku in range(8):
            if a[old, sku] == h[sku]:
                base *= 9
            elif retain:
                days[sku] = h[sku]
        for i, j in product(range(4), repeat=2):
            votes[i, days[i], j, days[j], days[item]] += base
        factors = []
        for env in ("LL", "LH", "HL", "HH"):
            high = env[int(old != now)] == "H"
            factors.append(base * (9 if high == retain else 1))
        worlds.append((days, np.asarray(factors, dtype=np.int64)))
    best = votes.argmax(axis=-1)
    score = np.zeros((324, 4, 4), dtype=np.int64)
    for index in range(324):
        i, continuation = _decode(index)
        for days, weight in worlds:
            r = days[i]
            j = continuation[r]
            s = days[j]
            actions = (*pred[i, r, j, s], best[i, r, j, s])
            for method, day in enumerate(actions):
                if day == days[item]:
                    score[index, method] += weight
    total = sum(weight for _, weight in worlds)
    tree = np.zeros((4, 2), dtype=np.int64)
    value = np.empty((4, 2, 4))
    oracle = score.max(axis=0)
    for reader in range(4):
        # Sort complete tree records rather than optimizing subtrees.
        options = []
        for i in range(324):
            counts = score[i, reader]
            options.append((max(oracle[reader] - counts), -sum(counts), i))
        tree[reader, 0] = min((s, i) for _, s, i in options)[1]
        tree[reader, 1] = min(options)[2]
        value[reader] = score[tree[reader], reader] / total
    return {"tree": tree, "value": value, "oracle": oracle / total, "best": best}


class DayRiskPlan(unittest.TestCase):
    def test_all_trees_and_worlds(self):
        inputs = _fixture(6)
        actual = robust(*inputs)
        for i, args in enumerate(zip(*inputs, strict=True)):
            expected = _enumerate(*args)
            for key, value in expected.items():
                np.testing.assert_array_equal(actual[key][i], value)

    def test_tie_break_prefers_sum_then_lowest_id(self):
        hits = np.array(
            [
                [5, 5, 5, 5],
                [5, 6, 6, 6],
                [5, 6, 6, 6],
                [10, 10, 10, 0],
                [0, 0, 0, 10],
            ],
            dtype=np.int64,
        )
        tree, selected, oracle = _pick(np.repeat(hits[None, :, None, :], 4, axis=2))
        np.testing.assert_array_equal(tree[0], [[3, 1]] * 4)
        np.testing.assert_array_equal(oracle, 10)
        np.testing.assert_array_equal(selected[0, 0], hits[[3, 1]])

    def test_uniform_reproduces_nominal_optimizer_across_blocks(self):
        args = _fixture(260)
        ref = solve(*args)
        actual = robust(*args)
        np.testing.assert_array_equal(actual["best"], ref["best"])
        for i, row in enumerate(actual["tree"]):
            for reader, number in enumerate(row[:, 0]):
                original = (2, 3, 4, 1)[reader]
                first, second = _decode(number)
                self.assertEqual(first, ref["first"][i, original])
                np.testing.assert_array_equal(second, ref["second"][i, original])
        np.testing.assert_allclose(
            actual["value"][:, :, 0].mean(axis=-1),
            ref["value"][:, [2, 3, 4, 1]],
            atol=1e-14,
            rtol=0,
        )
        regret = (actual["oracle"][:, :, None, :] - actual["value"]).max(axis=-1)
        self.assertTrue((regret[:, :, 1] <= regret[:, :, 0] + 1e-14).all())
        self.assertTrue((regret[:, :, 1] < regret[:, :, 0] - 1e-6).any())

    def test_large_weights_and_fully_tied_trees(self):
        a, h, item, pred = _fixture(1)
        a.fill(2)
        h.fill(2)
        pred.fill(2)
        out = robust(a, h, item, pred.astype(np.uint64))
        np.testing.assert_array_equal(out["tree"], 0)
        np.testing.assert_array_equal(out["value"], 1)
        np.testing.assert_array_equal(out["oracle"], 1)
        self.assertEqual(out["tree"].dtype, np.int64)
        self.assertEqual(out["value"].dtype, np.float64)
        with self.assertRaises(ValueError):
            robust(a, h, item, pred + 2)
