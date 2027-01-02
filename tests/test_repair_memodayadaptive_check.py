"""Synthetic delayed decisions scored by a scalar rational-number reference."""

import unittest
from fractions import Fraction

import numpy as np
from rtm_repair_memodayadaptive_check import _improves, check


def stream():
    rng = np.random.default_rng(59)
    source = rng.integers(2, size=(128, 8))
    first = source ^ (rng.random(source.shape) < 0.32)
    second = source ^ (rng.random(source.shape) < 0.19)
    changed = np.stack([rng.permutation([0] * 4 + [1] * 4) for _ in range(128)])
    tie = np.stack([rng.permutation(8) for _ in range(128)])
    rates = np.repeat([0.02, 0.85, 0.15, 0.55], 32)
    probe = source ^ (rng.random(source.shape) < rates[:, None])
    category = np.where(first != second, 0, 2 - changed)
    calls = np.zeros((7, 128, 8), dtype=np.int64)
    use = np.zeros_like(calls)
    for arm in range(7):
        for t in range(128):
            ordered = sorted(range(8), key=lambda j: (category[t, j], tie[t, j]))
            if arm == 0:
                selected = []
            elif arm == 1:
                selected = sorted(range(8), key=lambda j: tie[t, j])[:3]
            elif arm == 2:
                selected = ordered[:3]
            else:
                start = max(0, t - 19) if arm >= 4 else 0
                previous = slice(start, max(0, t - 3))
                selected_probe = calls[arm, previous] == 1
                wrong = (probe[previous] != source[previous]) & selected_probe
                risk = Fraction(1 + int(wrong.sum()), 2 + int(selected_probe.sum()))
                threshold = risk + (Fraction(1, 10) if arm == 6 else 0)
                useful = []
                for group in range(3):
                    member = category[previous] == group
                    errors = (first[previous] != source[previous]) & member
                    old = Fraction(1 + int(errors.sum()), 2 + int(member.sum()))
                    if old > threshold:
                        useful.append(group)
                selected = [k for k in ordered if category[t, k] in useful][:3]
            use[arm, t, selected] = 1
            calls[arm, t, selected or (ordered[:1] if arm >= 5 else [])] = 1
    seen = np.where(calls, probe, -1)
    choice = np.where(use, seen, first)
    public = {"first": first, "second": second, "changed": changed, "tie": tie}
    logs = {"calls": calls, "use": use, "seen": seen, "choice": choice}
    truth = {"source": source, "probe": probe}
    return (
        {k: np.repeat(v[None], 48, axis=0) for k, v in public.items()},
        {k: np.repeat(v[:, None], 48, axis=1) for k, v in logs.items()},
        {k: np.repeat(v[None], 48, axis=0) for k, v in truth.items()},
    )


class AdaptiveCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.public, cls.logs, cls.truth = stream()

    def test_exact_replay(self):
        result = check(self.public, self.logs, self.truth)
        np.testing.assert_array_equal(
            result, [7 * 48 * 128 * 8, self.logs["calls"].sum()]
        )
        self.assertEqual(result.dtype, np.int64)
        self.assertFalse(self.logs["calls"][3:5, :, :4].any())
        self.assertTrue((self.logs["calls"][5:, :, :4].sum(-1) == 1).all())
        self.assertFalse(self.logs["use"][5:, :, :4].any())

    def test_exact_boundary(self):
        # 3/5 minus 1/2 equals the cost and must be rejected.
        self.assertFalse(_improves(2, 3, 0, 0, True))
        self.assertTrue(_improves(2, 3, 0, 0, False))
        self.assertFalse(_improves(1, 2, 1, 2, False))
        self.assertTrue(_improves(3, 3, 0, 0, True))

    def test_never_observed_and_not_yet_released(self):
        hidden = ~self.logs["calls"].any(0)
        probe = self.truth["probe"].copy()
        probe[hidden] ^= 1
        source = self.truth["source"].copy()
        source[:, -4:] ^= 1
        check(self.public, self.logs, {"probe": probe, "source": source})

    def test_internally_consistent_wrong_call(self):
        for arm in range(7):
            with self.subTest(arm=arm):
                calls = self.logs["calls"].copy()
                calls[arm, 3, 42, 0] ^= 1
                seen = np.where(calls, self.truth["probe"], -1)
                choice = np.where(self.logs["use"], seen, self.public["first"])
                modified = {**self.logs, "calls": calls, "seen": seen, "choice": choice}
                with self.assertRaises((ValueError, AssertionError)):
                    check(self.public, modified, self.truth)

    def test_exploration_is_not_adoption(self):
        use = self.logs["use"].copy()
        use[5, 2, 0] = self.logs["calls"][5, 2, 0]
        choice = np.where(use, self.logs["seen"], self.public["first"])
        with self.assertRaisesRegex(AssertionError, "use arm 5"):
            check(self.public, {**self.logs, "choice": choice, "use": use}, self.truth)
