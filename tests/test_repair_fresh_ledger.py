"""Synthetic checks of per-tool evidence, rounding, and correction replay."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_fresh_ledger import replay


def exact_step(k, p, seen, draw):
    """Independently marginalize the possible faults with rational arithmetic."""
    p = Fraction(str(p))
    normal = Fraction(k, 128)
    if seen != -1:
        masses = []
        for prior, chance in ((normal, p), (1 - normal, 1 - p)):
            likelihood = sum(
                prob * Fraction(9 if bit == seen else 1, 10)
                for bit, prob in enumerate((1 - chance, chance))
            )
            masses.append(prior * likelihood)
        normal = masses[0] / sum(masses)
    position = 128 * (normal * Fraction(49, 50) + (1 - normal) * Fraction(1, 50))
    return int(position) + int(position % 1 > Fraction(str(draw)))


class FreshLedgerTest(unittest.TestCase):
    def test_exact_marginalization_and_separate_clocks(self):
        rng = np.random.default_rng(6213)
        tool = rng.integers(3, size=193)
        p = rng.choice([0, 0.125, 0.5, 0.65, 0.9, 1], size=len(tool))
        seen = rng.integers(-1, 2, size=len(tool))
        draw = rng.random(len(tool))
        before, after = replay(tool, p, seen, draw)
        self.assertEqual(before.shape, (len(tool), 3))
        self.assertEqual(after.shape, (3,))
        self.assertEqual(before.dtype, np.int64)
        for j in range(3):
            k = 64
            for t, selected in enumerate(tool):
                self.assertEqual(before[t, j], k)
                if selected == j:
                    k = exact_step(k, p[t], seen[t], draw[t])
            self.assertEqual(after[j], k)

    def test_unpurchased_only_advances_selected_tool(self):
        before, after = replay([1, 2, 1], [1.0, 0, 0], [1, -1, -1], [0.5] * 3)
        np.testing.assert_array_equal(
            before, [[64, 64, 64], [64, 113, 64], [64, 113, 64]]
        )
        np.testing.assert_array_equal(after, [64, 111, 64])
        # With an uninformative forecast, either report gives the same transition.
        for bit in (0, 1):
            _, paid = replay([1, 2, 1], [1.0, 0.5, 0.5], [1, bit, bit], [0.5] * 3)
            np.testing.assert_array_equal(paid, after)

    def test_round_up_only_for_strict_inequality(self):
        # A prior of 1/2 with p=13/16 gives posterior 3/4 on a positive report.
        boundary = 128 * (0.02 + 0.96 * 0.75) - 94
        for draw, expected in (
            (np.nextafter(boundary, 0), 95),
            (boundary, 94),
            (np.nextafter(boundary, 1), 94),
        ):
            _, after = replay([2], [0.8125], [1], [draw])
            self.assertEqual(after[2], expected)
        _, exact = replay([0], [0.5], [1], [0.0])
        np.testing.assert_array_equal(exact, [64] * 3)

    def test_damage_is_local_and_restoration_exact(self):
        tool = [1, 0, 2, 0, 1, 2, 0]
        p = [0.7, 0.875, 0.25, 0.5, 0.9, 0.8, 0.55]
        seen = np.array([0, 1, -1, 0, 1, 0, -1])
        draw = np.linspace(0.01, 0.99, len(tool))
        clean, terminal = replay(tool, p, seen, draw)
        seen[1] = 0
        damaged, changed = replay(tool, p, seen, draw)
        np.testing.assert_array_equal(damaged[:2], clean[:2])
        np.testing.assert_array_equal(damaged[:, 1:], clean[:, 1:])
        np.testing.assert_array_equal(changed[1:], terminal[1:])
        self.assertNotEqual(damaged[2, 0], clean[2, 0])
        self.assertNotEqual(changed[0], terminal[0])
        seen[1] = 1
        restored, final = replay(tool, p, seen, draw)
        np.testing.assert_array_equal(restored, clean)
        np.testing.assert_array_equal(final, terminal)

    def test_empty_ledger_and_invalid_rows(self):
        before, after = replay([], [], [], [])
        self.assertEqual(before.shape, (0, 3))
        np.testing.assert_array_equal(after, [64] * 3)
        for column, bad in (
            (0, [-1]),
            (0, [3]),
            (0, [1.0]),
            (0, [[1]]),
            (1, [-0.1]),
            (1, [1.1]),
            (1, [np.nan]),
            (1, [0.5, 0.6]),
            (2, [2]),
            (2, [-2]),
            (2, [0.1]),
            (2, ["1"]),
            (3, [1.0]),
            (3, [-0.1]),
            (3, [np.inf]),
        ):
            args = [[0], [0.5], [0], [0.7]]
            args[column] = bad
            with self.subTest(column=column, bad=bad), self.assertRaises(ValueError):
                replay(*args)
