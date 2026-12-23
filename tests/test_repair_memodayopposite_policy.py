"""Offline tests of the eight-release window and exact confidence rankings."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodayopposite_policy as policy


def fixture():
    rng = np.random.default_rng(263)
    shape = (64, 128, 8)
    public = {
        k: rng.integers(2, size=shape, dtype=np.int8)
        for k in ("first", "second", "changed")
    }
    public.update(
        {
            k: rng.random(shape).argsort(-1).astype(np.int8)
            for k in ("tie", "randomRank")
        }
    )
    truth = {k: rng.integers(2, size=shape, dtype=np.int8) for k in ("source", "probe")}
    return public, truth


def events(truth):
    for t in range(128):
        mask = yield truth["source"][:, t - 4] if t >= 4 else None
        if mask.shape != (1, 64, 8) or mask.dtype != bool or (mask.sum(-1) != 3).any():
            raise ValueError(
                "Expected one shared allocation with three calls per stream"
            )
        yield np.where(mask, truth["probe"][:, t], -1).astype(np.int8)


def reference(first, observed, category, counts):
    """Compute each binary distribution with fractions in source-zero order."""

    def error(k):
        failures, trials = map(int, counts[k])
        return Fraction(failures + 1, trials + 2)

    half = Fraction(1, 2)
    p = min(error(category), half)
    q = error(3)
    old = (first, 1 - p)
    if observed < 0:
        return [old] * 5
    fresh = (observed, 1 - q)
    outputs = [old, fresh, fresh if q < p else old]
    for e in (min(q, half), q):
        zero = (1 - p if first == 0 else p) * (1 - e if observed == 0 else e)
        one = (1 - p if first == 1 else p) * (1 - e if observed == 1 else e)
        outputs.append(
            (first if zero == one else int(one > zero), max(zero, one) / (zero + one))
        )
    return outputs


class OppositePolicyTest(unittest.TestCase):
    def test_shared_queries_and_rolling_counts(self):
        public, truth = fixture()
        logs = policy.stream(public, events(truth))
        for k in ("seen", "calls", "choice", "paired"):
            self.assertEqual(logs[k].dtype, np.int8)
        self.assertEqual(logs["counts"].shape, (64, 128, 4, 2))
        first = public["first"]
        group = np.where(first != public["second"], 0, 2 - public["changed"])
        rank = group * 8 + public["tie"]
        mask = rank <= np.sort(rank, axis=-1)[..., 2, None]
        np.testing.assert_array_equal(logs["calls"], mask)
        np.testing.assert_array_equal(logs["seen"], np.where(mask, truth["probe"], -1))
        np.testing.assert_array_equal(logs["paired"].sum(-1), 3)
        np.testing.assert_array_equal(logs["choice"][4], logs["choice"][5])
        np.testing.assert_array_equal(logs["paired"][5], public["randomRank"] < 3)
        for t in (0, 3, 4, 5, 11, 12, 53, 127):
            sl = slice(max(0, t - 11), max(0, t - 3))
            for k in range(4):
                selected = mask[:, sl] if k == 3 else group[:, sl] == k
                failed = (truth["probe"] if k == 3 else first)[:, sl] != truth[
                    "source"
                ][:, sl]
                expected = np.stack(
                    ((selected & failed).sum((1, 2)), selected.sum((1, 2))), axis=-1
                )
                np.testing.assert_array_equal(logs["counts"][:, t, k], expected)

    def test_fraction_reference_and_tie_order(self):
        public, truth = fixture()
        logs = policy.stream(public, events(truth))
        for t in (0, 4, 7, 12, 43, 126):
            for s in (0, 7, 36, 63):
                answers = []
                for j in range(8):
                    old = int(public["first"][s, t, j])
                    category = (
                        0
                        if old != public["second"][s, t, j]
                        else 2 - public["changed"][s, t, j]
                    )
                    answers.append(
                        reference(
                            old,
                            int(logs["seen"][s, t, j]),
                            category,
                            logs["counts"][s, t],
                        )
                    )
                for a in range(5):
                    ordered = sorted(
                        range(8),
                        key=lambda j: (-answers[j][a][1], public["tie"][s, t, j]),
                    )
                    np.testing.assert_array_equal(
                        logs["choice"][a, s, t], [row[a][0] for row in answers]
                    )
                    np.testing.assert_array_equal(
                        logs["paired"][a, s, t],
                        [int(j in ordered[:3]) for j in range(8)],
                    )

    def test_adverse_replies_and_raw_confidence(self):
        first = np.zeros((1, 8), dtype=np.int8)
        seen = np.array([[0, 1, 0, -1, -1, -1, -1, -1]], dtype=np.int8)
        tie = np.arange(8)[None]
        counts = np.array([[[3, 8], [0, 0], [0, 0], [8, 8]]])
        choice, paired = policy.decide(first, first, seen, tie, 7 - tie, counts)
        np.testing.assert_array_equal(choice[3], first)
        np.testing.assert_array_equal(choice[4, 0], [1, 0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(np.flatnonzero(paired[1]), [3, 4, 5])
        np.testing.assert_array_equal(np.flatnonzero(paired[4]), [0, 1, 2])
        np.testing.assert_array_equal(np.flatnonzero(paired[5]), [5, 6, 7])

    def test_unreleased_and_expired_feedback(self):
        public, truth = fixture()
        original = policy.stream(public, events(truth))
        truth["source"][:, 19] ^= 1
        altered = policy.stream(public, events(truth))
        for key in ("choice", "paired"):
            np.testing.assert_array_equal(
                original[key][:, :, :23], altered[key][:, :, :23]
            )
            np.testing.assert_array_equal(
                original[key][:, :, 31:], altered[key][:, :, 31:]
            )
        self.assertTrue((original["counts"][:, 23] != altered["counts"][:, 23]).any())

    def test_reject_early_feedback_or_missing_observations(self):
        public, truth = fixture()
        with self.assertRaises(ValueError):
            policy.stream(public, iter([truth["source"][:, 0]]))

        def empty():
            yield None
            yield np.full((1, 64, 8), -1)

        with self.assertRaises(ValueError):
            policy.stream(public, empty())
