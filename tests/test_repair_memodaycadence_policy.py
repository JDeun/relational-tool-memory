"""Synthetic scheduling and paired replays for intermittent monitor calls."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycadence_policy as policy


def fixture():
    shape = (64, 128, 8)
    public = {k: np.zeros(shape, dtype=np.int8) for k in ("first", "second", "changed")}
    public["tie"] = np.broadcast_to(np.arange(8, dtype=np.int8), shape)
    # Stream 0 has only stable reports. Stream 1 has one stable report,
    # except for the first batch that triggers active monitoring.
    public["second"][1, :, :7] = 1
    public["second"][1, 4, 7] = 1
    source = np.zeros(shape, dtype=np.int8)
    probe = np.zeros((2, *shape), dtype=np.int8)
    probe[0] = 1
    probe[0, 1, 5:7, 7] = 0
    return public, source, probe


def events(source, probe):
    for t in range(128):
        calls = yield source[:, t - 4] if t >= 4 else None
        if (
            calls.shape != (2, 4, 64, 8)
            or calls.dtype != bool
            or (calls.sum(-1) != 3).any()
        ):
            raise ValueError("Incorrect query shape or budget")
        yield np.where(calls, probe[:, None, :, t], -1).astype(np.int8)


class CadenceTest(unittest.TestCase):
    def test_independent_cooldowns_and_reset(self):
        gate = policy.Cadence()
        signals = np.full((2, 64, 6), -1, dtype=np.int8)
        active = np.ones((2, 64), dtype=bool)
        signals[0, :2, 0] = 0
        signals[1, 1, 1] = 0
        actual = []
        for t in range(6):
            active[0, 1] = t != 1
            allowed = gate(t, active, signals[..., :t])
            self.assertEqual(allowed.dtype, np.bool_)
            actual.append(allowed)
        flags = np.stack(actual)
        np.testing.assert_array_equal(flags[:, 0, 0], [1, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(flags[:, 0, 1], [1, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(flags[:, 1, 1], [1, 1, 0, 0, 1, 1])
        self.assertTrue(flags[:, :, 2:].all())

    def test_incidental_matches_are_not_monitors(self):
        public, source, probe = fixture()
        probe[0, 0, 5:7, 0] = 0
        logs = policy.stream(public, events(source, probe))
        np.testing.assert_array_equal(logs["seen"][0, 3, 0, 4:8, 0], [1, 0, 0, 1])
        np.testing.assert_array_equal(logs["signal"][0, 0, 4:8], [0, -1, -1, 0])
        np.testing.assert_array_equal(logs["override"][0, 0, 4:8], 0)
        np.testing.assert_array_equal(logs["signal"][1], -1)
        np.testing.assert_array_equal(logs["calls"][:, 2], logs["calls"][:, 3])

    def test_retry_absence_and_continue_after_matches(self):
        public, source, probe = fixture()
        logs = policy.stream(public, events(source, probe))
        np.testing.assert_array_equal(
            logs["signal"][0, 1, 4:11], [-1, 1, 1, 0, -1, -1, 0]
        )
        np.testing.assert_array_equal(
            logs["override"][0, 1, 4:11], [0, 1, 2, 2, 0, 0, 0]
        )
        np.testing.assert_array_equal(
            logs["calls"][0, 3, 1, 4:11, 7], [0, 1, 1, 1, 0, 0, 1]
        )

    def test_report_replays_full_original_arms_on_separate_channel(self):
        public, source, probe = fixture()

        @contextmanager
        def fresh():
            yield events(source, probe)

        with (
            patch.object(policy.data, "PINS", {8843: "synthetic"}),
            patch.object(policy.data, "read", return_value=public) as read,
            patch.object(policy.data, "channel", side_effect=fresh) as channels,
        ):
            meta, logs = policy.report()
        read.assert_called_once_with(8843)
        self.assertEqual(channels.call_count, 2)
        self.assertEqual(meta["sources"], ["synthetic"])
        self.assertEqual(meta["run"], 8844)
        continuous = policy.prior.stream(public, events(source, probe))
        self.assertEqual(len(logs), 10)
        for key, value in continuous.items():
            np.testing.assert_array_equal(
                logs["continuous" + key.capitalize()], value, strict=True
            )
        for key in ("calls", "seen", "choice"):
            np.testing.assert_array_equal(logs[key][:, :2], continuous[key][:, :2])
        self.assertTrue((logs["signal"] != continuous["signal"]).any())
