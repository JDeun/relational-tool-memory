"""Check the greedy public question tree by literal rational enumeration."""

import unittest
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
from rtm_repair_memodaypair_plan import plan


def _worlds(a, h):
    worlds = []
    for b, d, retain in product(range(4), range(4), (False, True)):
        history = prod(
            Fraction(3, 4) if observed == old else Fraction(1, 12)
            for observed, old in zip(h, a[b])
        )
        transition = Fraction(1, 2) if d == b else Fraction(1, 6)
        outcome = tuple(
            h[i] if retain and h[i] != a[b][i] else a[d][i] for i in range(8)
        )
        worlds.append((outcome, history * transition / 8))
    return worlds


def _branches(worlds, question):
    children = [[] for _ in range(4)]
    for outcome, probability in worlds:
        children[outcome[question]].append((outcome, probability))
    return children


def _target_mass(worlds):
    tally = [[Fraction() for _ in range(4)] for _ in range(4)]
    for result, probability in worlds:
        for index, day in enumerate(result[4:]):
            tally[index][day] += probability
    return tally


def _choose(worlds, allowed):
    def value(item):
        return sum(
            max(counts)
            for child in _branches(worlds, item)
            for counts in _target_mass(child)
        )

    return max(allowed, key=value)


def _predict(worlds, default):
    if not worlds:
        return default
    counts = _target_mass(worlds)
    denominator = sum(counts[0])
    return np.array([[float(x / denominator) for x in row] for row in counts])


def _enumerate(a, h):
    worlds = _worlds(a.tolist(), h.tolist())
    total = sum(weight for _, weight in worlds)
    first = _choose(worlds, range(4))
    second = []
    prob = np.empty((21, 4, 4))
    mass = np.empty((4, 4))
    prob[0] = _predict(worlds, None)
    for r, parent in enumerate(_branches(worlds, first)):
        second.append(_choose(parent, [i for i in range(4) if i != first]))
        prob[1 + r] = _predict(parent, prob[0])
        for s, leaf in enumerate(_branches(parent, second[r])):
            prob[5 + 4 * r + s] = _predict(leaf, prob[1 + r])
            mass[r, s] = sum(weight for _, weight in leaf) / total
    return first, second, prob, mass


class DayPairPlanTest(unittest.TestCase):
    def test_exact_choices_all_branches(self):
        rng = np.random.default_rng(309)
        a = rng.integers(4, size=(20, 4, 8), dtype=np.uint8)
        h = rng.integers(4, size=(20, 8))
        z = plan(a, h)
        self.assertEqual(set(z), {"first", "second", "oracle", "mass"})
        self.assertEqual(z["first"].shape, (20,))
        self.assertEqual(z["second"].shape, (20, 4))
        self.assertEqual(z["oracle"].shape, (20, 21, 4, 4))
        self.assertEqual(z["mass"].shape, (20, 4, 4))
        self.assertEqual(z["oracle"].dtype, np.float64)
        self.assertEqual(z["mass"].dtype, np.float64)
        self.assertTrue(np.all(z["first"][:, None] != z["second"]))
        changed = False
        for i in range(len(a)):
            q, follow, prob, mass = _enumerate(a[i], h[i])
            self.assertEqual(q, z["first"][i])
            np.testing.assert_array_equal(follow, z["second"][i])
            np.testing.assert_allclose(z["oracle"][i], prob, atol=1e-14, rtol=0)
            np.testing.assert_allclose(z["mass"][i], mass, atol=1e-14, rtol=0)
            reachable = mass.sum(1) > 0
            changed |= len(set(z["second"][i, reachable])) > 1
        self.assertTrue(changed)

    def test_ties_and_unreachable_children(self):
        a = np.zeros((2, 4, 8), dtype=int)
        h = np.ones((2, 8), dtype=int)
        h[1, :3] = 0
        z = plan(a, h)
        np.testing.assert_array_equal(z["first"], [0, 3])
        np.testing.assert_array_equal(z["second"], [[1] * 4, [0] * 4])
        np.testing.assert_array_equal(z["mass"][0], np.diag([0.5, 0.5, 0, 0]))
        np.testing.assert_array_equal(z["mass"][1, :, 0], [0.5, 0.5, 0, 0])
        for i, r, s in np.ndindex(2, 4, 4):
            p = z["oracle"][i]
            if r > 1:
                np.testing.assert_array_equal(p[r + 1], p[0])
            else:
                np.testing.assert_array_equal(p[r + 1, :, r], 1)
            if z["mass"][i, r, s] == 0:
                np.testing.assert_array_equal(p[5 + 4 * r + s], p[1 + r])

    def test_batching_and_provider_order(self):
        rng = np.random.default_rng(772)
        a = rng.integers(4, size=(1027, 4, 8))
        h = rng.integers(4, size=(1027, 8))
        z = plan(a, h)
        rows = [1025, 0, 1026, 1023]
        subset = plan(a[rows, ::-1], h[rows])
        for key, arr in z.items():
            np.testing.assert_array_equal(arr[rows], subset[key])

    def test_bad_public_inputs(self):
        a = np.zeros((2, 4, 8), dtype=int)
        h = np.zeros((2, 8), dtype=int)
        for profiles, history in (
            (a + 4, h),
            (a, h - 1),
            (a, h.astype(float)),
            (a[:, :2], h),
            (a, h[:1]),
        ):
            with self.assertRaises(ValueError):
                plan(profiles, history)


if __name__ == "__main__":
    unittest.main()
