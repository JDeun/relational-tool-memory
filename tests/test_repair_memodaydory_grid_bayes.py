"""Synthetic posterior checks by exact marginalization of appended queries."""

import unittest
from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
from rtm_repair_memodaydory_grid_bayes import posterior


def _integrate(mask, rows):
    # Integrate p**s * (1-p)**f by expanding (1-p)**f, not via Beta moments.
    groups = {}
    for context, option, success in rows:
        bits = (option, context % 2, (context // 2) % 2, context // 4)
        key = tuple(v for i, v in enumerate(bits) if mask & (1 << i))
        groups.setdefault(key, []).append(success)
    result = Fraction(1)
    for outcomes in groups.values():
        s = sum(outcomes)
        f = len(outcomes) - s
        result *= sum(Fraction((-1) ** j * comb(f, j), s + j + 1) for j in range(f + 1))
    return result


def _exact(rows, query, setting):
    if setting is not None:
        rows = [row for row in rows if row[1] == setting]
    active = range(16) if setting is None else range(0, 16, 2)
    mass = [_integrate(m, rows) if m in active else Fraction(0) for m in range(16)]
    normalizer = sum(mass)
    joint = [[Fraction(0), Fraction(0)] for _ in range(2)]
    avg = [Fraction(0), Fraction(0)]
    second = [Fraction(0), Fraction(0)]
    for m in active:
        for i, j in product((False, True), repeat=2):
            both = rows + [(query, 0, i), (query, 1, j)]
            joint[i][j] += _integrate(m, both) / normalizer
        for opt in (0, 1):
            score = 2 * _integrate(m, rows + [(query, opt, True)]) / mass[m] - 1
            avg[opt] += mass[m] * score / normalizer
            second[opt] += mass[m] * score**2 / normalizer
    return {
        "mass": [v / normalizer for v in mass],
        "scores": avg,
        "variance": [v - u**2 for u, v in zip(avg, second, strict=True)],
        "joint": joint,
    }


class TestGridBayes(unittest.TestCase):
    def setUp(self):
        self.rows = [
            (0, 0, False),
            (0, 1, True),
            (1, 0, False),
            (3, 1, False),
            (4, 0, True),
            (6, 1, True),
        ]

    def test_exact_joint_and_moments(self):
        for setting, context in product((None, 0, 1), (0, 5)):
            with self.subTest(setting=setting, context=context):
                actual = posterior(self.rows, context, setting=setting)
                expected = _exact(self.rows, context, setting)
                self.assertEqual(set(actual), set(expected))
                for key, reference in expected.items():
                    self.assertEqual(actual[key].dtype, np.float64)
                    self.assertEqual(actual[key].shape, np.shape(reference))
                    np.testing.assert_allclose(
                        actual[key],
                        np.asarray(reference, dtype=float),
                        rtol=1e-14,
                        atol=1e-15,
                    )

    def test_uniform_empty_and_filtered(self):
        raw = posterior([], 7)
        np.testing.assert_array_equal(raw["mass"], np.full(16, 1 / 16))
        np.testing.assert_array_equal(raw["variance"], [0.0, 0.0])
        np.testing.assert_allclose(raw["joint"], np.array([[7, 5], [5, 7]]) / 24)
        only = posterior([(1, 0, True)], 7, setting=1)
        np.testing.assert_array_equal(only["mass"], np.tile([1 / 8, 0.0], 8))
        np.testing.assert_allclose(only["joint"], np.array([[2, 1], [1, 2]]) / 6)

    def test_evidence_order_and_option_swap(self):
        swapped = [(x, 1 - o, y) for x, o, y in self.rows]
        for setting in (None, 0, 1):
            reference = posterior(self.rows, 2, setting=setting)
            reordered = posterior(self.rows[::-1], 2, setting=setting)
            mirror = posterior(
                swapped, 2, setting=None if setting is None else 1 - setting
            )
            for key, value in reference.items():
                np.testing.assert_array_equal(value, reordered[key])
                wanted = (
                    value
                    if key == "mass"
                    else value.T
                    if key == "joint"
                    else value[::-1]
                )
                np.testing.assert_allclose(mirror[key], wanted)

    def test_evidence_validation(self):
        for records, context, setting in [
            (self.rows + self.rows[:1], 2, 1),
            ([(8, 1, False)], 2, None),
            ([(0, 2, False)], 2, None),
            ([(1, 0, 1)], 2, None),
            ([(1, 0)], 2, None),
            ([], False, None),
            ([], 8, None),
            ([], 0, -1),
        ]:
            with (
                self.subTest(records=records, context=context, setting=setting),
                self.assertRaises(ValueError),
            ):
                posterior(records, context, setting=setting)
