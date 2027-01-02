"""Synthetic exact-fraction reference for noisy, delayed source checks."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_memodayopposite_check import _top_three, check


def _stream(seed):
    rng = np.random.default_rng(seed)
    source = rng.integers(2, size=(128, 8))
    first = source ^ (rng.random(source.shape) < 0.3)
    second = source ^ (rng.random(source.shape) < 0.2)
    changed = np.stack([rng.permutation([0] * 4 + [1] * 4) for _ in source])
    tie = np.stack([rng.permutation(8) for _ in source])
    random = np.stack([rng.permutation(8) for _ in source])
    rates = np.repeat([0.9, 0.02, 0.65, 0.1], 32)
    probe = source ^ (rng.random(source.shape) < rates[:, None])
    # A balanced prior and consistently inverted probes expose the exact
    # half-probability tie and the first usable return at t=4.
    first[:8] = source[:8] ^ (np.arange(8) % 2)
    second[:8] = 1 - first[:8]
    probe[:8] = 1 - source[:8]
    group = np.where(first != second, 0, 2 - changed)
    calls = np.zeros_like(source)
    counts = np.zeros((128, 4, 2), dtype=np.int64)
    choice = np.zeros((6, 128, 8), dtype=np.int8)
    paired = np.zeros_like(choice)
    half = Fraction(1, 2)
    for t in range(128):
        query = sorted(range(8), key=lambda i: (group[t, i], tie[t, i]))[:3]
        calls[t, query] = 1
        for prev in range(max(0, t - 11), t - 3):
            for j in range(8):
                counts[t, group[prev, j]] += [first[prev, j] != source[prev, j], 1]
                if calls[prev, j]:
                    counts[t, 3] += [probe[prev, j] != source[prev, j], 1]
        rates = [Fraction(int(f) + 1, int(n) + 2) for f, n in counts[t]]
        for arm in range(6):
            confidence = []
            for i in range(8):
                p = min(half, rates[group[t, i]])
                q = rates[3]
                selected = first[t, i]
                weight = 1 - p
                if i in query:
                    if arm == 1 or (arm == 2 and q < p):
                        selected = probe[t, i]
                        weight = 1 - q
                    elif arm >= 3:
                        if arm == 3:
                            q = min(half, q)
                        likelihood = 1 - q if first[t, i] == probe[t, i] else q
                        keep, reverse = (1 - p) * likelihood, p * (1 - likelihood)
                        if reverse > keep:
                            selected = 1 - selected
                        weight = max(keep, reverse) / (keep + reverse)
                confidence.append(weight)
                choice[arm, t, i] = selected
            if arm == 5:
                paired[arm, t] = random[t] < 3
            else:
                order = sorted(range(8), key=lambda i: (-confidence[i], tie[t, i]))
                paired[arm, t, order[:3]] = 1
    public = {
        "first": first,
        "second": second,
        "changed": changed,
        "tie": tie,
        "randomRank": random,
    }
    policy = {
        "calls": calls,
        "seen": np.where(calls, probe, -1),
        "counts": counts,
        "choice": choice,
        "paired": paired,
    }
    truth = {"source": source, "probe": probe}
    return public, policy, truth


class OppositeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        streams = [_stream(40), _stream(41)]
        cls.public, cls.policy, cls.truth = [
            {
                key: np.stack(
                    [a[key], b[key]] * 32, axis=int(key in ("choice", "paired"))
                ).astype(np.int64 if key == "counts" else np.int8)
                for key in a
            }
            for a, b in zip(*streams, strict=True)
        ]

    def test_exact_online_replay(self):
        self.assertIsNone(check(self.public, self.policy, self.truth))
        calls = self.policy["calls"][:, 4].astype(bool)
        self.assertFalse(self.policy["counts"][:, :4].any())
        np.testing.assert_array_equal(
            self.policy["choice"][4, :, 4][calls], self.truth["source"][:, 4][calls]
        )
        np.testing.assert_array_equal(
            self.policy["choice"][3, :, 4], self.public["first"][:, 4]
        )
        self.assertFalse(self.policy["paired"][1, :, 4][calls].any())

    def test_equal_rational_confidences_break_ties_by_priority(self):
        rank = np.array([6, 2, 3, 5, 0, 4, 7, 1])
        num = np.arange(1, 9, dtype=np.int64)
        np.testing.assert_array_equal(_top_three(num, 2 * num, rank), rank < 3)

    def test_unseen_probes_and_unreleased_labels_excluded(self):
        probe = self.truth["probe"].copy()
        probe[self.policy["calls"] == 0] ^= 1
        source = self.truth["source"].copy()
        source[:, -4:] ^= 1
        check(self.public, self.policy, {"source": source, "probe": probe})

    def test_tampered_released_counter_rejected(self):
        counts = self.policy["counts"].copy()
        counts[20, 54, 3, 0] += 1
        with self.assertRaisesRegex(AssertionError, "released counts"):
            check(self.public, {**self.policy, "counts": counts}, self.truth)

    def test_tampered_choice_and_routing_rejected(self):
        for key, arm in (("choice", 4), ("paired", 2), ("paired", 5)):
            with self.subTest(key=key, arm=arm):
                altered = self.policy[key].copy()
                altered[arm, 63, 127, 4] ^= 1
                with self.assertRaises(AssertionError):
                    check(self.public, {**self.policy, key: altered}, self.truth)
