"""Independent enumeration via directed walks and explicit slot permutations."""

import math
import unittest
from itertools import combinations, permutations

import numpy as np
from rtm_repair_triplet_symmetry import audit


def brute_force(w, k):
    # Use a different labeling and edge order from the module under test.
    query = (70, 90)
    edges = [(i, 90) for i in range(k)]
    edges += [(70, j + 12) for j in range(k)]
    edges += [(i, i + 12) for i in reversed(range(k))]

    def is_walk(a, b, c):
        return a[0] == 70 and a[1] == b[1] and b[0] == c[0] and c[1] == 90

    def score(triple):
        matches = [
            a[axis] == b[axis]
            for axis in (0, 1)
            for a, b in combinations((query, *triple), 2)
        ]
        return math.fsum(value for value, use in zip(w, matches, strict=True) if use)

    total, selected = [], []
    for items in combinations(edges, 3):
        orders = list(permutations(items))
        scores = list(map(score, orders))
        full = math.fsum(map(math.exp, scores))
        projected = 6 * math.exp(math.fsum(scores) / 6)
        total.append((full, projected))
        if any(is_walk(*order) for order in orders):
            selected.append((full, projected))
    return np.sum(selected, axis=0) / np.sum(total, axis=0)


class TripletSymmetryTest(unittest.TestCase):
    def test_uniform_and_group_sizes(self):
        for k in (2, 3):
            result = audit(np.zeros(12, dtype=np.float32), k)
            self.assertEqual(set(result), {"spread", "mass", "symmetricMass", "bound"})
            self.assertTrue(all(type(x) is float for x in result.values()))
            self.assertEqual(result["spread"], 0)
            self.assertAlmostEqual(result["mass"], k / math.comb(3 * k, 3))
            self.assertEqual(result["mass"], result["symmetricMass"])
            self.assertAlmostEqual(result["bound"], 1 / (2 * k - 1))

    def test_explicit_permutation_average(self):
        w = np.array([1, 4, -3, 2, 3, 2, 3, 2, 7, 5, 7, 5], dtype=np.float32)
        for k in (2, 3):
            result = audit(w, k)
            mass, projected = brute_force(w, k)
            self.assertAlmostEqual(result["mass"], mass, places=13)
            self.assertAlmostEqual(result["symmetricMass"], projected, places=13)
            self.assertEqual(result["spread"], 7)
            self.assertLessEqual(projected, result["bound"])

    def test_projection_and_large_logits(self):
        rng = np.random.default_rng(6148)
        for k in (2, 3):
            for scale in (0.01, 1, 30, 10000):
                for _ in range(15):
                    w = rng.normal(size=12) * scale
                    sym = np.repeat(w.reshape(4, 3).mean(axis=1), 3)
                    original = audit(w, k)
                    projected = audit(sym, k)
                    self.assertEqual(projected["spread"], 0)
                    self.assertAlmostEqual(original["symmetricMass"], projected["mass"])
                    self.assertLessEqual(
                        original["symmetricMass"], original["bound"] + 1e-12
                    )
                    self.assertTrue(0 <= original["mass"] <= 1)

    def test_bound_is_tight_for_two_paths(self):
        # With equal endpoint weights, favor triples with two internal matches.
        result = audit(np.repeat([0.0, 50.0, 0.0, 50.0], 3), 2)
        self.assertAlmostEqual(result["mass"], 1 / 3)
        self.assertAlmostEqual(result["symmetricMass"], 1 / 3)

    def test_asymmetric_walk_detector_can_exceed_symmetric_bound(self):
        w = np.full(12, -20.0)
        w[[0, 5, 8, 9]] = 20
        for k in (2, 3):
            result = audit(w, k)
            self.assertGreater(result["mass"], 0.999)
            self.assertLessEqual(result["symmetricMass"], result["bound"])
            self.assertEqual(result["spread"], 40)

    def test_invalid_inputs(self):
        for k in (0, 4, 2.0, True):
            with self.assertRaises(ValueError):
                audit(np.zeros(12), k)
        for x in (
            np.zeros((4, 3)),
            np.zeros(11),
            np.full(12, np.inf),
            np.full(12, np.nan),
        ):
            with self.assertRaises(ValueError):
                audit(x, 2)
