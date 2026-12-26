"""Synthetic evidence ordering, symmetry, restoration and ridge checks."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memodaydory_grid_bayes import posterior
from rtm_repair_memodaydory_grid_memory import _controls, _trust
from rtm_repair_memodaydory_ladder_prior import derive


def _basis(c, k):
    values = [1 if b == "1" else -1 for b in f"{c:03b}{k}"]
    return [1, *values, *(a * b for a, b in combinations(values, 2))]


class LadderPriorTest(unittest.TestCase):
    def setUp(self):
        self.rows = [(c, k, (c + k) % 3 == 1) for c in (6, 5, 2, 3, 1) for k in (1, 0)]

    def test_sorted_columns_and_subset_mass(self):
        result = derive(self.rows, 0)
        mass = posterior(self.rows, 0)["mass"]
        for key, value in result.items():
            expected = {
                "individual": (5,),
                "relation": (5,),
                "change": (5,),
                "tau": (),
                "signed": (2, 5),
            }
            self.assertEqual(value.shape, expected.get(key, (2,)))
            self.assertEqual(value.dtype, np.int64 if key == "change" else np.float64)
        for i, c in enumerate((1, 2, 3, 5, 6)):
            labels = [1 if (c + k) % 3 == 1 else -1 for k in (0, 1)]
            np.testing.assert_array_equal(result["signed"][:, i], labels)
            changed = labels[0] != labels[1]
            self.assertEqual(result["change"][i], int(changed))
            same = [
                m
                for m in range(16)
                if all(not ((m >> (j + 1)) & 1) or not ((c >> j) & 1) for j in range(3))
            ]
            self.assertAlmostEqual(result["individual"][i], sum(mass[m] for m in same))
            self.assertAlmostEqual(
                result["relation"][i], sum(mass[m] for m in same if m % 2 == changed)
            )
        self.assertEqual(result["tau"].item(), _trust(self.rows))
        for k in (0, 1):
            self.assertEqual(
                result["single"][k], posterior(self.rows, 0, setting=k)["scores"][k]
            )
        self.assertEqual(result["near"][0], 0.0)

    def test_restoration_and_swap(self):
        before = derive(self.rows, 7)
        altered = self.rows.copy()
        c, k, y = altered[3]
        altered[3] = (c, k, not y)
        self.assertFalse(np.array_equal(before["change"], derive(altered, 7)["change"]))
        altered[3] = self.rows[3]
        after = derive(altered[::-1], 7)
        mirror = derive([(c, 1 - k, y) for c, k, y in self.rows], 7)
        for key, values in before.items():
            np.testing.assert_array_equal(values, after[key])
            ref = (
                values
                if key in ("individual", "relation", "change", "tau")
                else values[::-1]
            )
            np.testing.assert_array_equal(ref, mirror[key])

    def test_all_five_context_designs(self):
        rng = np.random.default_rng(4493)
        for contexts in combinations(range(8), 5):
            x = next(i for i in range(8) if i not in contexts)
            rows = [(c, k, bool(rng.integers(2))) for c in contexts for k in (0, 1)]
            design = np.array([_basis(c, k) for c, k, _ in rows])
            y = np.array([1.0 if b else -1.0 for _, _, b in rows])
            # Independent augmented least squares, leaving the intercept free.
            augmented = np.vstack((design, np.eye(11)[1:]))
            w = np.linalg.lstsq(augmented, np.r_[y, np.zeros(10)], rcond=None)[0]
            target = np.array([_basis(x, k) for k in (0, 1)]) @ w
            np.testing.assert_allclose(
                _controls(rows, x)[1], target, atol=1e-12, rtol=1e-12
            )

    def test_majority_tie_and_validation(self):
        tied = [(c, k, bool(k)) for c, k, _ in self.rows]
        result = derive(tied, 0)
        np.testing.assert_array_equal(result["frequency"], [-1.0, 1.0])
        np.testing.assert_array_equal(result["majority"], [0.0, 0.0])
        for rows, x in (
            (self.rows, 5),
            (self.rows[:-1], 0),
            (self.rows[:-1] + [self.rows[-2]], 0),
            (self.rows[:-1] + [(1, 0, 1)], 0),
            (self.rows[:-1] + [(4, 0, True)], 0),
            (self.rows, -1),
        ):
            with self.assertRaises(ValueError):
                derive(rows, x)
