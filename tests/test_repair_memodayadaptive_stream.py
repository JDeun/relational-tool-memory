"""Mechanism tests on synthetic constant and shifting observation channels."""

import unittest

import numpy as np
import rtm_repair_memodayadaptive_data as data
from rtm_repair_memodayadaptive_policy import stream
from rtm_repair_memodayadaptive_score import summarize
from rtm_repair_memodayadaptive_verify import verify


def simulate(delayed):
    def events():
        for t in range(128):
            query = yield None if t < 4 else delayed[:, t - 4]
            yield np.where(query, 1, -1)

    panel = np.zeros_like(delayed)
    public = {
        "first": panel,
        "second": 1 - panel,
        "changed": np.broadcast_to(np.arange(8) % 2, panel.shape),
        "tie": np.broadcast_to(np.arange(8), panel.shape),
    }
    logs = stream(public, events())
    truth = {
        "source": delayed,
        "probe": np.ones_like(delayed),
        "regime": np.tile(np.repeat([3, 0, 1, 2], 32), (48, 1)),
    }
    return public, logs, truth


class Trust(unittest.TestCase):
    def test_no_future_leak(self):
        source = np.zeros((48, *data.SHAPE), int)
        before = simulate(source)[1]
        source[:, 8:] = 1
        after = simulate(source)[1]
        for k in before:
            np.testing.assert_array_equal(before[k][:, :, :12], after[k][:, :, :12])
        self.assertFalse(np.array_equal(before["use"][5], after["use"][5]))

    def test_cost_and_recovery(self):
        source = np.zeros((48, *data.SHAPE), int)
        source[:, 32:] = 1
        public, logs, truth = simulate(source)
        score = summarize(public, logs, truth)
        result = verify(public, logs, truth, score)
        self.assertEqual(result["episodes"], 48)
        self.assertEqual(logs["calls"][5, :, :4].sum(), 48 * 4)
        self.assertEqual(logs["use"][5, :, :4].sum(), 0)
        self.assertEqual(logs["use"][5, :, -1].sum(), 48 * 3)
        score["calls"][5] += 1
        with self.assertRaises(AssertionError):
            verify(public, logs, truth, score)

    def test_reject_overbudget(self):
        with data.channel() as events:
            self.assertIsNone(next(events))
            with self.assertRaises(ValueError):
                events.send(np.ones((7, 48, 8), dtype=bool))
