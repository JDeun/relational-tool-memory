"""Synthetic observations and paired stream checks for the stop-reversing rule."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaystopflip_policy as policy
import rtm_repair_memodaystopflip_score as score
import rtm_repair_memodaystopflip_verify as verify


def fixture():
    rng = np.random.default_rng(47)
    shape = (64, 128, 8)
    source = rng.integers(2, size=shape, dtype=np.int8)
    first, second = source ^ (rng.random((2, *shape)) < 0.25)
    tie = rng.random(shape).argsort(axis=-1).astype(np.int8)
    changed = (rng.random(shape).argsort(axis=-1) < 4).astype(np.int8)
    regime = np.stack([rng.permutation(4) for _ in range(64)]).repeat(32, axis=1)
    noise = rng.random(shape)
    probes = np.stack(
        [
            source ^ (noise < np.array([0.0, 0.1, 0.35, q])[regime, None])
            for q in (0.75, 0.4)
        ]
    )
    public = {"first": first, "second": second, "tie": tie, "changed": changed}
    hidden = {"source": source, "regime": regime, "probe": probes}

    def events():
        for t in range(128):
            ask = yield source[:, t - 4] if t >= 4 else None
            yield np.where(ask, probes[:, None, :, t], -1)

    logs = policy.stream(public, events())
    return public, logs, hidden


class StopFlipTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.logs, cls.hidden = fixture()

    def test_missing_monitor_uses_a_slot_and_inactive_resets(self):
        votes = np.array([[1, 1, -1, 0, 1, -1, 1, 1, -1, 1]])
        active = np.ones_like(votes, dtype=bool)
        active[0, 5] = False
        np.testing.assert_array_equal(
            verify.overrides(active, votes), [[1, 2, 2, 0, 1, 0, 1, 2, 2, 2]]
        )

    def test_exact_decision_replay_and_paired_percentiles(self):
        result = score.score(self.logs, self.hidden)
        panels = dict(enumerate([self.public, self.logs, self.hidden, result], 8838))
        with (
            patch.object(verify.data, "read", side_effect=panels.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in panels}),
        ):
            meta, verified = verify.report()
            self.assertEqual(meta["run"], 8842)
            self.assertEqual(verified["passed"], result["passed"])
            result["ci"][0, 1, 2, 0] += 0.01
            with self.assertRaisesRegex(AssertionError, "ci"):
                verify.report()

    def test_unavailable_feedback_is_excluded(self):
        source = self.hidden["source"].copy()
        source[:, -4:] ^= 1
        probe = self.hidden["probe"].copy()
        probe[~self.logs["calls"].any(1)] ^= 1
        hidden = {**self.hidden, "source": source, "probe": probe}
        verify.check(self.public, self.logs, hidden)

    def test_tampered_anchor_override_or_choice(self):
        for name in ("calls", "signal", "override", "choice"):
            altered = self.logs[name].copy()
            altered.flat[-1] = int(altered.flat[-1] != 1)
            with self.subTest(name=name), self.assertRaises(AssertionError):
                verify.check(self.public, {**self.logs, name: altered}, self.hidden)

    def test_gates_require_good_moderate_panel(self):
        regime = np.tile(np.repeat([3, 0, 1, 2], 32), (64, 1))
        correct = np.zeros((2, 4, 64, 128, 8), dtype=bool)
        correct[0, 3] = True
        self.assertTrue(verify.summarize(correct, regime)["passed"])
        correct[1, 0] = True
        self.assertFalse(verify.summarize(correct, regime)["passed"])
