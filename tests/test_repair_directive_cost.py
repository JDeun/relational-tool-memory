"""Independent R6500 check of review budgets and activation counts."""

import math
import unittest

import numpy as np


def verify_cost(open_first, open_both, review, extra_tokens, expected):
    """Check selective, count-matched and token-matched policies for one model."""
    first, both, chosen = map(np.asarray, (open_first, open_both, review))
    for flags in (first, both, chosen):
        if flags.shape != (120,) or flags.dtype.kind != "b":
            raise ValueError("Expected 120 boolean flags per vector")
    tokens = np.asarray(extra_tokens)
    if tokens.shape != (120,) or tokens.dtype.kind not in "iu" or np.any(tokens <= 0):
        raise ValueError("Expected 120 positive integer token costs")
    want = np.asarray(expected)
    if (
        want.shape != (3, 4)
        or want.dtype.kind not in "iuf"
        or not np.isfinite(want).all()
    ):
        raise ValueError("Expected a finite 3 by 4 result")

    reads = spent = total = 0
    for selected, cost in zip(chosen, tokens, strict=True):
        total += int(cost)
        if selected:
            reads += 1
            spent += int(cost)

    error = 0.0
    for row, uniform in enumerate((None, reads / 120, spent / total)):
        # Each request either retains the first answer or uses both readings.
        active = [[], [], []]
        correct = []
        for i in range(120):
            p = float(chosen[i]) if uniform is None else uniform
            group = i // 48
            for chance, opened in ((1 - p, first[i]), (p, both[i])):
                if opened:
                    active[group].append(chance)
                if group < 2 and opened == (group == 0):
                    correct.append(chance)
        # Each of the two scored tasks has 48 requests.
        actual = [math.fsum(group) for group in active] + [math.fsum(correct) / 96]
        for j, value in enumerate(actual):
            error = max(error, abs(value - float(want[row, j])))
    if error > 1e-12:
        raise ValueError(f"Review budget discrepancy {error}")
    return error


class DirectiveCostTest(unittest.TestCase):
    def test_distinct_budgets_and_ordinary_activation(self):
        first = np.zeros(120, bool)
        chosen = np.r_[np.ones(48, bool), np.zeros(60, bool), np.ones(12, bool)]
        tokens = np.where(chosen, 3, 1)
        expected = [[48, 0, 12, 1], [24, 24, 12, 0.5], [36, 36, 18, 0.5]]
        self.assertEqual(verify_cost(first, ~first, chosen, tokens, expected), 0)
        expected[0][-1] = 0.9
        with self.assertRaises(ValueError):
            verify_cost(first, ~first, chosen, tokens, expected)

    def test_review_can_close_and_budgets_include_ordinary_questions(self):
        first = np.ones(120, bool)
        both = np.arange(120) < 48
        tokens = np.ones(120, dtype=np.int64)
        tokens[96:] = 3
        expected = [[48, 0, 0, 1], [48, 19.2, 9.6, 0.8], [48, 96 / 7, 48 / 7, 6 / 7]]
        self.assertLess(verify_cost(first, both, ~both, tokens, expected), 1e-12)

    def test_review_none_or_all(self):
        first = np.arange(120) % 2 == 0
        both = np.zeros(120, bool)
        for review, row in ((both, [24, 24, 12, 0.5]), (~both, [0, 0, 0, 0.5])):
            tokens = np.arange(1, 121)
            self.assertEqual(verify_cost(first, both, review, tokens, [row] * 3), 0)

    def test_reject_invalid_inputs(self):
        flags = np.zeros(120, bool)
        args = [flags, flags, flags, np.ones(120, int), [[0, 0, 0, 0.5]] * 3]
        for i, bad in (
            (0, flags[:96]),
            (1, flags.astype(int)),
            (2, flags[:, None]),
            (3, np.arange(120)),
            (3, np.ones(120)),
            (4, np.full((3, 4), np.nan)),
            (4, np.zeros((4, 3))),
        ):
            with self.subTest(index=i), self.assertRaises(ValueError):
                verify_cost(*args[:i], bad, *args[i + 1 :])


if __name__ == "__main__":
    unittest.main()
