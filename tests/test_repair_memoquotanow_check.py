"""Closed-form short histories for the immediate audit timing check."""

import unittest

import numpy as np
from rtm_repair_memoquotanow_check import check


def synthetic():
    # Both first receipts agree. The second agrees in row zero only.
    audit = np.array(
        [
            [[0, 0, 0, 1, 1], [1, 1, 1, 0, 1]],
            [[0, 1, 1, 1, 0], [1, 0, 0, 0, 1]],
        ]
    )
    # On the second receipt the shared likelihood is 182/256 or 74/256
    # versus 128/256 under independent directions.
    first = [7 / 8, 11 / 16]
    posterior = np.array(
        [
            [first, [55 / 62, 287 / 310], [49 / 62, 127 / 155]],
            [first, [125 / 202, 41 / 202], [119 / 202, 28 / 101]],
        ]
    )
    shared = np.array([[1 / 2, 91 / 155, 91 / 155], [1 / 2, 37 / 101, 37 / 101]])
    yes = [1, 0, 1, 1, 1, 1]
    start = [yes, [1, 0, 0, 1, 1, 1]]
    mixed = [[1, 0, 1, -1, 1, 0], [1, 0, -1, -1, -1, -1]]
    choices = np.array([[start, [yes, yes], [yes, yes]], [start, mixed, mixed]])
    return audit, posterior, shared, choices


class ImmediateAudit(unittest.TestCase):
    def test_immediate_and_one_final_transition(self):
        audit, post, shared, choices = synthetic()
        self.assertTrue(check(audit, post, shared, choices))
        audit[..., 4] ^= 1
        choices[..., 2:] *= -1
        self.assertTrue(check(audit, 1 - post, shared, choices))
        audit[..., 1] ^= 1
        self.assertTrue(check(audit, 1 - post, shared, choices))

    def test_no_or_single_receipt(self):
        audit, post, shared, choices = synthetic()
        empty = np.zeros((2, 1, 2, 6), dtype=int)
        empty[..., 0] = 1
        self.assertTrue(
            check(audit[:, :0], np.full((2, 1, 2), 0.5), shared[:, :1], empty)
        )
        post[:, 1] = [25 / 32, 41 / 64]
        self.assertTrue(
            check(audit[:, :1], post[:, :2], shared[:, [0, 0]], choices[:, [0, 0]])
        )

    def test_current_and_future_errors_detected(self):
        for field, index in (
            (0, (0, 1, 3)),
            (1, (1, 0, 0)),
            (1, (0, 2, 1)),
            (2, (1, 1)),
            (3, (0, 0, 1, 3)),
            (3, (1, 2, 0, 5)),
        ):
            values = synthetic()
            values[field][index] = 1 - values[field][index]
            with (
                self.subTest(field=field, index=index),
                self.assertRaises(AssertionError),
            ):
                check(*values)
        # A one-block delay at the start and a missing final transition both fail.
        audit, post, shared, choices = synthetic()
        for tick, wrong in ((0, 0.5), (2, post[:, 1])):
            changed = post.copy()
            changed[:, tick] = wrong
            with self.assertRaises(AssertionError):
                check(audit, changed, shared, choices)

    def test_reject_bad_inputs(self):
        audit, post, shared, choices = synthetic()
        for bad in (audit[..., :4], audit[:, ::-1], audit * 2, audit.astype(float)):
            with self.assertRaises(ValueError):
                check(bad, post, shared, choices)
        for field in (1, 2):
            for bad in (-0.1, 1.1, np.inf, np.nan):
                arrays = synthetic()
                arrays[field].flat[-1] = bad
                with self.assertRaises(ValueError):
                    check(*arrays)
        for bad in (choices[:, :-1], choices.astype(float), choices * 2):
            with self.assertRaises(ValueError):
                check(audit, post, shared, bad)
