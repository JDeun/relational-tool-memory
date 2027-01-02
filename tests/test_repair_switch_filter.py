"""Synthetic verification of the direction filter against exact joint masses."""

import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from rtm_repair_switch_filter import update


def _exact(prior, p, seen, hazard):
    prior, p, hazard = (Fraction(str(v)) for v in (prior, p, hazard))
    total, retained = Fraction(), Fraction()
    for normal, fault, correct, switch in product((0, 1), repeat=4):
        reported = fault if correct else 1 - fault
        if seen != -1 and seen != reported:
            continue
        probability = prior if normal else 1 - prior
        probability *= p if fault == normal else 1 - p
        probability *= Fraction(9 if correct else 1, 10)
        probability *= hazard if switch else 1 - hazard
        total += probability
        if normal != switch:
            retained += probability
    return float(retained / total)


def _dense(grid, p, seen, hazard):
    lo, hi, fraction = update(grid, p, seen, hazard)
    unit = np.eye(len(grid))
    return unit[lo] * (1 - fraction[..., None]) + unit[hi] * fraction[..., None]


class SwitchFilterTest(unittest.TestCase):
    def test_broadcast_against_exact_joint_enumeration(self):
        grid = np.array([0.000004, 0.07, 0.31, 0.42, 0.83, 0.999996])
        p = np.array([[0.0], [0.15], [0.5], [0.95], [1.0]])
        seen = np.array([-1, 0, 1])
        for h in (0, 0.07, 0.5, 0.9, 1):
            lo, hi, fraction = update(grid, p, seen, h)
            for v in (lo, hi, fraction):
                self.assertEqual(v.shape, (5, 3, 6))
            self.assertEqual(fraction.dtype, np.float64)
            self.assertTrue(np.issubdtype(lo.dtype, np.integer))
            self.assertTrue(np.issubdtype(hi.dtype, np.integer))
            self.assertTrue(((0 <= lo) & (hi < len(grid)) & (lo + 1 == hi)).all())
            self.assertTrue(((0 <= fraction) & (fraction <= 1)).all())
            mass = _dense(grid, p, seen, h)
            np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-15, rtol=0)
            reference = np.empty(lo.shape)
            for i, j, k in np.ndindex(reference.shape):
                reference[i, j, k] = _exact(grid[k], p[i, 0], seen[j], h)
            np.testing.assert_allclose(
                mass @ grid, reference.clip(grid[0], grid[-1]), atol=5e-16, rtol=0
            )

    def test_scalar_missing_or_uninformative_reports(self):
        grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        eye = np.eye(len(grid))
        for p, seen in ((0.7, -1), (0.5, 0), (0.5, 1)):
            np.testing.assert_array_equal(_dense(grid, p, seen, 0), eye)
            np.testing.assert_array_equal(_dense(grid, p, seen, 1), eye[::-1])
        for seen in (-1, 0, 1):
            np.testing.assert_array_equal(_dense(grid, 1, seen, 0.5), eye[[2] * 5])

    def test_switch_occurs_after_report_and_conserves_unclipped_mean(self):
        grid = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
        p, h = 1.0, 0.25
        low, high = _dense(grid, p, [0, 1], h) @ grid
        # At prior 1/2 a positive report gives posterior 0.9, then prior 0.7.
        self.assertAlmostEqual(high[2], 0.7)
        self.assertAlmostEqual(low[2], 0.3)
        chance = 0.9 * grid + 0.1 * (1 - grid)
        np.testing.assert_allclose(
            chance * high + (1 - chance) * low, _dense(grid, p, -1, h) @ grid
        )

    def test_boundary_clipping_and_direction_symmetry(self):
        grid = np.array([0.3, 0.7])
        np.testing.assert_array_equal(_dense(grid, 1, 0, 0), [[1, 0], [1, 0]])
        np.testing.assert_array_equal(_dense(grid, 1, 1, 0), [[0, 1], [0, 1]])
        p = np.array([0.11, 0.68, 0.93])
        np.testing.assert_allclose(
            _dense(grid, p, 1, 0.13), _dense(grid, 1 - p, 0, 0.13)
        )

    def test_invalid_inputs(self):
        for grid in (
            [],
            [0.5],
            [[0, 1]],
            [-0.1, 1],
            [0, 2],
            [0.5, 0.5],
            [1, 0],
            [0, np.nan],
        ):
            with self.assertRaises(ValueError):
                update(grid, 0.4, 0, 0.05)
        for p, seen, h in (
            (np.inf, 0, 0),
            (-0.01, 0, 0),
            (1.2, -1, 0),
            (0.3, 2, 0),
            (0.3, -2, 0),
            (0.3, 0.5, 0),
            (0.3, np.nan, 0),
            (0.3, 0, -0.1),
            (0.3, 0, 1.1),
            (0.3, 0, [0.1]),
            (0.3, 0, np.nan),
            ([0.3, 0.7], [0, 1, -1], 0),
            ("0.3", 0, 0),
        ):
            with self.assertRaises(ValueError):
                update([0, 1], p, seen, h)
