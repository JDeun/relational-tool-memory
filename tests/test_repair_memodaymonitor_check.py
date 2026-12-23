"""Synthetic online reference for the delayed monitor decision audit."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_memodaymonitor_check import check


def stream(seed, initial_error):
    rng = np.random.default_rng(seed)
    source = rng.integers(2, size=(128, 8))
    first = source ^ (rng.random(source.shape) < 0.3)
    second = source ^ (rng.random(source.shape) < 0.2)
    changed = np.stack([rng.permutation([0] * 4 + [1] * 4) for _ in source])
    tie = np.stack([rng.permutation(8) for _ in source])
    error = np.repeat([0.15, 0.9, 0.1, 0.5], 32)
    probe = source ^ (rng.random(source.shape) < error[:, None])
    # Four initial sentinels followed by four batches with no stable agreement.
    second[:4] = first[:4]
    probe[:4] = first[:4] ^ initial_error
    second[4:8] = 1 - first[4:8]
    group = np.where(first != second, 0, 2 - changed)
    calls = np.zeros((7, 128, 8), dtype=np.int8)
    use = np.zeros_like(calls)
    for arm in range(7):
        votes = []
        for t in range(128):
            order = sorted(range(8), key=lambda i: (group[t, i], tie[t, i]))
            if arm == 0:
                calls[arm, t, order[:3]] = use[arm, t, order[:3]] = 1
                continue
            width = 4 if arm in (2, 4) else 16
            stop = max(0, t - 3)
            past = slice(max(0, stop - width), stop)
            observed = calls[arm, past].astype(bool)
            bad = (probe[past] != source[past]) & observed
            risk = Fraction(1 + int(bad.sum()), 2 + int(observed.sum()))
            permitted = []
            for k in range(3):
                items = group[past] == k
                wrong = items & (first[past] != source[past])
                if Fraction(1 + int(wrong.sum()), 2 + int(items.sum())) > risk:
                    permitted.append(k)
            if arm in (5, 6):
                if votes[-4:].count(True) >= 3:
                    permitted = [0, 1]
                if votes[-4:].count(False) >= 3:
                    permitted = []
            sent = [i for i in order if arm >= 3 and group[t, i] == 2][:1]
            pool = [i for i in order if i not in sent]
            if arm in (1, 2, 6):
                pool = [i for i in pool if group[t, i] in permitted]
            query = sent + pool[: 3 - len(sent)]
            calls[arm, t, query or order[:1]] = 1
            for i in query:
                if i not in sent and group[t, i] in permitted:
                    use[arm, t, i] = 1
            votes.append(bool(first[t, sent[0]] == probe[t, sent[0]]) if sent else None)
    seen = np.where(calls, probe, -1)
    choice = np.where(use, seen, first)
    return (
        {"first": first, "second": second, "changed": changed, "tie": tie},
        {"calls": calls, "use": use, "seen": seen, "choice": choice},
        {"source": source, "probe": probe},
    )


class MonitorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a, b = stream(930, 0), stream(931, 1)
        cls.public, cls.logs, cls.truth = [
            {
                k: np.stack([x[k], y[k]] * 48, axis=int(i == 1)).astype(np.int8)
                for k in x
            }
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        ]

    def test_exact_replay_and_prior_only_alert(self):
        out = check(self.public, self.logs, self.truth)
        np.testing.assert_array_equal(out, [7 * 96 * 128 * 8, self.logs["calls"].sum()])
        use, calls = self.logs["use"], self.logs["calls"]
        self.assertFalse(use[1:, :, :3].any())
        self.assertEqual(use[5, 0, 3].sum(), 2)
        self.assertEqual(use[5, 1, 3].sum(), 0)
        self.assertEqual(calls[6, 1, 4].sum(), 1)
        self.assertEqual(use[6, 1, 4].sum(), 0)
        self.assertTrue((calls[3:6] == calls[3]).all())
        self.assertTrue((calls[3:6].sum(-1) == 3).all())
        self.assertTrue((calls[1:3, :, :4].sum(-1) == 1).all())

    def test_unobserved_probes_and_delayed_truth_do_not_affect_decisions(self):
        hidden = ~self.logs["calls"].any(axis=0)
        probe = self.truth["probe"].copy()
        probe[hidden] ^= 1
        source = self.truth["source"].copy()
        source[:, -4:] ^= 1
        check(self.public, self.logs, {"source": source, "probe": probe})

    def test_incorrect_query_with_consistent_answer_rejected_in_every_arm(self):
        for arm in range(7):
            with self.subTest(arm=arm):
                calls = self.logs["calls"].copy()
                calls[arm, 95, 127, 0] ^= 1
                seen = np.where(calls, self.truth["probe"], -1)
                use = self.logs["use"] & calls
                choice = np.where(use, seen, self.public["first"])
                logs = {"calls": calls, "use": use, "seen": seen, "choice": choice}
                with self.assertRaisesRegex(AssertionError, f"calls arm {arm}"):
                    check(self.public, logs, self.truth)

    def test_sentinel_never_adopted_even_when_value_matches(self):
        use = self.logs["use"].copy()
        index = np.flatnonzero(
            self.logs["calls"][5, 0, 0] & (1 - self.public["changed"][0, 0])
        )
        self.assertEqual(index.size, 1)
        use[5, 0, 0, index] = 1
        with self.assertRaisesRegex(AssertionError, "use arm 5"):
            check(self.public, {**self.logs, "use": use}, self.truth)

    def test_rejects_malformed_ties(self):
        tie = self.public["tie"].copy()
        tie[5, 121] = 0
        with self.assertRaises(ValueError):
            check({**self.public, "tie": tie}, self.logs, self.truth)
