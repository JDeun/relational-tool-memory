"""Synthetic matches, missing monitor slots and independent cadence replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycadence_policy as policy
import rtm_repair_memodaycadence_score as score
import rtm_repair_memodaycadence_verify as verify


def _fixture():
    rng = np.random.default_rng(147)
    shape = (64, 128, 8)
    source = rng.integers(2, size=shape, dtype=np.int8)
    first, second = source ^ (rng.random((2, *shape)) < 0.2)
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
    # No stable agreement at t=4. At 5 a disagreement triggers two skips
    # even though the ordinary top three also contain a stable agreement.
    first[0, :10] = second[0, :10] = source[0, :10]
    probes[:, 0, :10] = 1 - source[0, :10]
    second[0, 4] = 1 - first[0, 4]
    changed[0, 5:10] = 0
    public = {"first": first, "second": second, "tie": tie, "changed": changed}
    hidden = {"source": source, "regime": regime, "probe": probes}

    def events():
        for t in range(128):
            ask = yield source[:, t - 4] if t >= 4 else None
            yield np.where(ask, probes[:, None, :, t], -1)

    sparse = policy.stream(public, events())
    old = policy.prior.stream(public, events())
    logs = {**sparse, **{"continuous" + k.capitalize(): v for k, v in old.items()}}
    return public, logs, hidden


class CadenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.logs, cls.hidden = _fixture()

    def test_exact_two_skips_retry_and_reset(self):
        signal = np.array([[0, -1, -1, 1, 1, 0, -1, 1]])
        active = np.ones_like(signal, dtype=bool)
        active[0, 6] = False
        np.testing.assert_array_equal(
            verify.scheduled(active, signal),
            [[True, False, False, True, True, True, False, True]],
        )
        np.testing.assert_array_equal(
            self.logs["signal"][0, 0, 4:9], [-1, 0, -1, -1, 0]
        )

    def test_incidental_observation_does_not_become_a_signal(self):
        signal = self.logs["signal"].copy()
        signal[0, 0, 6] = 0
        with self.assertRaises(AssertionError):
            verify.check(self.public, {**self.logs, "signal": signal}, self.hidden)

    def test_tampered_continuous_or_sparse_choice(self):
        for key in ("continuousChoice", "choice"):
            altered = self.logs[key].copy()
            altered[0, 3, 21, 67, 4] ^= 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                verify.check(self.public, {**self.logs, key: altered}, self.hidden)

    def test_replay_with_paired_intervals(self):
        panels = {8843: self.public, 8844: self.logs, 8845: self.hidden}
        with (
            patch.object(verify.data, "read", side_effect=panels.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in range(8843, 8847)}),
        ):
            panels[8846] = score.report()[1]
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8847)
            self.assertEqual(result["efficient"], panels[8846]["efficient"])
            panels[8846]["extraCI"][0, 0] += 0.05
            with self.assertRaisesRegex(AssertionError, "extraCI"):
                verify.report()

    def test_monitor_reduction_boundary_and_separate_primary_gate(self):
        correct = np.zeros((2, 4, 64, 128, 8), dtype=bool)
        prior = correct.copy()
        correct[0] = True
        counts = np.array([[100, 70], [80, 80]])
        result = verify.summarize(correct, prior, counts, self.hidden["regime"])
        self.assertTrue(result["efficient"])
        self.assertFalse(result["passed"])
        counts[0, 1] += 1
        self.assertFalse(
            verify.summarize(correct, prior, counts, self.hidden["regime"])["efficient"]
        )
