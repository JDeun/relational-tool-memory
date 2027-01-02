"""Synthetic tests for cause-conditioned direction switches by local evidence."""

import unittest

import numpy as np
from rtm_repair_memodaycausefact_events import events

eq = np.testing.assert_array_equal


class CauseEvents(unittest.TestCase):
    def setUp(self):
        self.bank = {
            "old": np.ones((1, 32), np.int8),
            "truth": np.ones((1, 2, 32), np.int8),
            "site": np.zeros((1, 2, 2, 4, 5, 8), np.int8),
            "reply": np.zeros((1, 2, 2, 4, 5, 8), np.int8),
        }
        # One example of each visited evidence class.
        self.bank["site"][:, :, :, 1, 4] = [0, 1, 2, 3, 4, 2, 3, 4]
        self.bank["reply"][:, :, :, 1, 4] = [1, -1, 1, -1, -1, 1, 1, -1]
        self.bank["truth"][:, 1] = -1
        shape = (1, 2, 2, 4, 32)
        self.policy = {
            "ticks": np.full(shape, 2, np.uint8),
            "prior": np.full(shape, 2, np.uint8),
            "cause": np.zeros(shape, np.uint8),
        }
        self.policy["cause"][:, 1, 0, 1] = 2
        self.policy["cause"][:, 1, 1, 1] = 1
        self.labels = np.zeros((16, 16, 2), bool)
        self.labels[:, :, 1] = True
        self.scores = np.zeros((2, 2, 24, 3, 3, 16, 16))
        self.scores[:, :, 0, 0, 2] = 1
        self.scores[1, 0, 3, 1, 0] = 1
        self.scores[0, 1, 4, 2, 1] = 1

    def compute(self):
        return events(self.scores, self.bank, self.policy, self.labels)

    def test_no_changes_and_confusion(self):
        result = self.compute()
        for value in result.values():
            self.assertEqual(value.dtype, np.int64)
        eq(result["switch"], 0)
        eq(result["visits"], [[54, 2, 2, 2, 2, 2]] * 2)
        eq(result["changed"], 0)
        eq(result["confusion"], [[[1, 0, 0], [1, 0, 0]], [[0, 0, 1], [0, 1, 0]]])

    def test_gross_counts_and_tie(self):
        self.policy["ticks"][:, :, :, 1, 4] = 0
        self.policy["ticks"][:, 1, 0, 1, 3] = 1
        result = self.compute()
        expected = np.zeros((2, 2, 2, 3, 6, 2), np.int64)
        expected[:, :, 0, 0, 5] = [16, 16]
        expected[1, 0, 1, 1, 5] = [16, 0]
        expected[0, 1, 1, 2, 4] = [0, 16]
        eq(result["switch"], expected)
        eq(result["changed"], [[0, 0, 0, 0, 0, 2], [0, 0, 0, 0, 1, 2]])

    def test_second_address_for_same_context(self):
        self.policy["ticks"][:, 0, 0, 1, [1, 17]] = 0
        self.labels[1, :3, 0] = True
        result = self.compute()
        eq(result["switch"][:, :, 0, 0, 0], np.tile([13, 3], (2, 2, 1)))
        eq(result["switch"][:, :, 0, 0, 2], np.tile([13, 3], (2, 2, 1)))
        eq(result["switch"].sum(), 128)

    def test_invalid_input(self):
        for arr, idx, bad in (
            (self.policy["cause"], (0, 0, 1, 1, 5), 2),
            (self.policy["prior"], (0, 0, 1, 1, 4), 0),
            (self.bank["site"], (0, 0, 1, 1, 4, 0), 2),
            (self.scores, (0, 0, 0, 0, 0, 0, 0), np.inf),
        ):
            previous = arr[idx]
            arr[idx] = bad
            with self.subTest(index=idx), self.assertRaises(ValueError):
                self.compute()
            arr[idx] = previous
