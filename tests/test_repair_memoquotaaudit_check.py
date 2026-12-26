"""Closed-form probability checks for one and two synthetic audit receipts."""

import unittest

import numpy as np
from rtm_repair_memoquotaaudit_check import _decision, check


def synthetic():
    # The first history has two matches, the second a match then a miss.
    # Each first observation contributes likelihood 1/2 under either scope.
    audit = np.array(
        [
            [[0, 0, 0, 1, 1], [1, 1, 1, 0, 1]],
            [[0, 1, 1, 1, 0], [1, 0, 0, 0, 1]],
        ]
    )
    prior = [1 / 2, 1 / 2]
    first = [25 / 32, 41 / 64]
    posterior = np.array(
        [
            [prior, first, [49 / 62, 127 / 155]],
            [prior, first, [119 / 202, 28 / 101]],
        ]
    )
    shared = np.array([[1 / 2, 1 / 2, 91 / 155], [1 / 2, 1 / 2, 37 / 101]])
    empty = [1, 0, 0, 0, 0, 0]
    yes = [1, 0, 1, 1, 1, 1]
    initially = [empty, empty]
    after = [yes, [1, 0, 0, 1, 1, 1]]
    choices = np.array(
        [
            [initially, after, [yes, yes]],
            [initially, after, [[1, 0, 1, -1, 1, 0], [1, 0, -1, -1, -1, -1]]],
        ]
    )
    return audit, posterior, shared, choices


class TestAuditFilterReplay(unittest.TestCase):
    def test_forecasts_before_each_receipt(self):
        audit, post, shared, choices = synthetic()
        for ticks in (1, 2, 3):
            self.assertTrue(
                check(
                    audit[:, : ticks - 1],
                    post[:, :ticks],
                    shared[:, :ticks],
                    choices[:, :ticks],
                )
            )
        # Exchanging both observation polarities mirrors every posterior.
        audit[:, :, 4] ^= 1
        choices[..., 2:] *= -1
        self.assertTrue(check(audit, 1 - post, shared, choices))
        audit[:, :, 1] ^= 1
        self.assertTrue(check(audit, 1 - post, shared, choices))

    def test_disagreement_is_detected(self):
        for field, index in (
            (0, (0, 1, 3)),
            (1, (1, 1, 1)),
            (2, (0, 2)),
            (3, (0, 0, 0, 3)),
            (3, (1, 2, 0, 5)),
        ):
            args = synthetic()
            args[field][index] = 1 - args[field][index]
            with (
                self.subTest(field=field, index=index),
                self.assertRaises(AssertionError),
            ):
                check(*args)
        audit, post, shared, choices = synthetic()
        shared[1, 0] += 5e-13
        self.assertTrue(check(audit, post, shared, choices))
        shared[1, 0] += 2e-12
        with self.assertRaises(AssertionError):
            check(audit, post, shared, choices)

    def test_decision_boundaries(self):
        for margin in (0, 1 / 8):
            low, high = 0.5 - margin, 0.5 + margin
            values = np.array(
                [low - 2e-12, low - 5e-13, low, 0.5, high, high + 5e-13, high + 2e-12]
            )
            np.testing.assert_array_equal(
                _decision(values, margin), [-1, 0, 0, 0, 0, 0, 1]
            )

    def test_invalid_layout_or_values(self):
        audit, post, shared, choices = synthetic()
        for bad in (audit[:, :, 1:], audit[:, ::-1], audit * 2, audit.astype(float)):
            with self.assertRaises(ValueError):
                check(bad, post, shared, choices)
        with self.assertRaises(ValueError):
            check(audit, post[:, :-1], shared, choices)
        with self.assertRaises(ValueError):
            check(audit, post, shared, choices.astype(float))
        post[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            check(audit, post, shared, choices)


if __name__ == "__main__":
    unittest.main()
