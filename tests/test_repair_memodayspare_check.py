"""R8794 synthetic reference with exact fractions and scalar priority lists."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_memodayspare_check import check


def _stream(seed, missing):
    rng = np.random.default_rng(seed)
    source = rng.integers(2, size=(128, 8))
    first = source ^ (rng.random(source.shape) < 0.3)
    second = source ^ (rng.random(source.shape) < 0.2)
    rates = np.repeat([0.85, 0.05, 0.4, 0.1], 32)
    probe = source ^ (rng.random(source.shape) < rates[:, None])
    changed = np.stack([rng.permutation([0] * 4 + [1] * 4) for _ in source])
    tie = np.stack([rng.permutation(8) for _ in source])
    first[:8] = second[:8] = probe[:8] = source[:8]
    if missing:
        # The first exploration matches the record but isn't a stable monitor.
        second[0] ^= 1
    cls = np.where(first != second, 0, 2 - changed)
    calls = np.zeros((7, 128, 8), dtype=np.int8)
    use = np.zeros_like(calls)
    for arm in range(7):
        votes = []
        for t in range(128):
            order = sorted(range(8), key=lambda i: (cls[t, i], tie[t, i]))
            if arm == 0:
                calls[arm, t, order[:3]] = use[arm, t, order[:3]] = 1
                continue
            stop = max(0, t - 3)
            past = slice(max(0, stop - (16 if arm % 2 else 4)), stop)
            queried = calls[arm, past].astype(bool)
            errors = (probe[past] != source[past]) & queried
            risk = Fraction(1 + int(errors.sum()), 2 + int(queried.sum()))
            allowed = set()
            for k in range(3):
                items = cls[past] == k
                bad = (first[past] != source[past]) & items
                if Fraction(1 + int(bad.sum()), 2 + int(items.sum())) > risk:
                    allowed.add(k)
            selected = [i for i in order if cls[t, i] in allowed][:3]
            stable = [i for i in order if cls[t, i] == 2]
            urgent = [i for i in order if cls[t, i] < 2]
            monitor = False
            if selected:
                calls[arm, t, selected] = use[arm, t, selected] = 1
            elif arm >= 5 and sum(votes[-4:]) >= 3 and urgent:
                calls[arm, t, urgent[0]] = use[arm, t, urgent[0]] = 1
            elif arm >= 3 and stable:
                calls[arm, t, stable[0]] = 1
                monitor = first[t, stable[0]] == probe[t, stable[0]]
            else:
                calls[arm, t, order[0]] = 1
            votes.append(int(monitor))
    seen = np.where(calls, probe, -1)
    choice = np.where(use, seen, first)
    return (
        {"first": first, "second": second, "changed": changed, "tie": tie},
        {"calls": calls, "use": use, "seen": seen, "choice": choice},
        {"source": source, "probe": probe},
    )


class SpareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a, b = _stream(18, False), _stream(19, True)
        cls.public, cls.logs, cls.truth = [
            {
                k: np.stack([x[k], y[k]] * 48, axis=int(i == 1)).astype(np.int8)
                for k in x
            }
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        ]

    def test_reference_and_expiring_votes(self):
        totals = check(self.public, self.logs, self.truth)
        np.testing.assert_array_equal(
            totals, [7 * 96 * 128 * 8, self.logs["calls"].sum()]
        )
        for arm in (5, 6):
            # Recovery at 3 and 4 consumes a query but casts no vote at 5.
            np.testing.assert_array_equal(
                self.logs["use"][arm, 0, :6].sum(-1), [0, 0, 0, 1, 1, 0]
            )
            self.assertEqual(self.logs["use"][arm, 1, 3].sum(), 0)
            # Batch zero had conflicts only. At four, both unobserved
            # agreement classes have risk 1/2 versus probe risk 1/3.
            # The three eligible orders take precedence over recovery.
            self.assertEqual(self.logs["use"][arm, 1, 4].sum(), 3)

    def test_no_extra_probe_even_when_two_slots_are_free(self):
        for arm in range(1, 7):
            counts = self.logs["use"][arm].sum(-1)
            self.assertTrue((counts == 1).any())
            np.testing.assert_array_equal(
                self.logs["calls"][arm].sum(-1), np.maximum(counts, 1)
            )

    def test_unobserved_values_and_unreleased_feedback(self):
        source = self.truth["source"].copy()
        source[:, -4:] ^= 1
        probe = self.truth["probe"].copy()
        probe[~self.logs["calls"].any(0)] ^= 1
        check(self.public, self.logs, {"source": source, "probe": probe})

    def test_changed_call_with_consistent_seen_and_choice(self):
        for arm in range(7):
            with self.subTest(arm=arm):
                calls = self.logs["calls"].copy()
                calls[arm, 95, 127, 2] ^= 1
                seen = np.where(calls, self.truth["probe"], -1)
                use = calls & self.logs["use"]
                choice = np.where(use, seen, self.public["first"])
                logs = {"calls": calls, "use": use, "seen": seen, "choice": choice}
                with self.assertRaisesRegex(AssertionError, f"calls arm {arm}"):
                    check(self.public, logs, self.truth)

    def test_missing_adoption_rejected_even_if_choice_identical(self):
        use = self.logs["use"].copy()
        use[6, 0, 3] = 0
        with self.assertRaisesRegex(AssertionError, "use arm 6"):
            check(self.public, {**self.logs, "use": use}, self.truth)
