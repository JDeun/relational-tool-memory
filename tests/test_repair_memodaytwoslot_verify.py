"""Synthetic two-task state copies, address swaps and answer checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaytwoslot_data as data
import rtm_repair_memodaytwoslot_policy as policy
import rtm_repair_memodaytwoslot_score as scoring
import rtm_repair_memodaytwoslot_verify as verify


def example():
    rng = np.random.default_rng(23)
    obs = {
        **data.assignments(890401),
        "questions": np.full(64, "item?"),
        "reports": np.full((64, 4, 2), "statement"),
        "display": rng.integers(2, size=(64, 4)),
    }
    p = np.arange(64)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    source = rng.integers(2, size=64)
    truth = {"source": source, "truth": reports, "target": reports[p, :, source]}
    ep = {
        "choice": source ^ (p % 10 == 1),
        "median": 2.0 + np.arange(64).reshape(2, 2, 2, 8),
    }
    return obs, ep, truth


def capture(ep, truth, model):
    p = np.arange(64)
    rows = np.arange(32)
    code = 2 * ep["choice"][:32] + ep["choice"][32:]
    bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    slots = np.zeros((32, 20, 4, 4), dtype=np.float32)
    slots[:, :, :2] = np.eye(4)[:2]
    slots[:, :, 2:] = np.eye(4)[2:]
    slots[:, :4, 2:] = np.eye(4)[bits]
    slots[:, 4:8, 2:] = np.eye(4)[bits] * 4
    slots[:, 12:16] = slots[:, :4]
    for n, c in enumerate((code, code ^ 2, code), start=17):
        slots[:, n] = slots[rows, c]
    cosine = (slots[:, :, 2:, :2] > 0).astype(np.float32)
    actual = cosine.argmax(-1)
    actual[:, 8:12] = bits
    actual[:, 12:16] = bits[:, ::-1]
    median = ep["median"][model]
    threshold = median[p // 32, p % 2, 2]
    scores = np.zeros((64, 20, 4, 2, 2))
    for state in (*range(4), *range(12, 16), 17, 18, 19):
        b = actual[p % 32, state, p // 32]
        scores[:, state, :, 0, 0] = threshold[:, None] + truth["truth"][p, :, b]
    scores[:, 4:8, :, 0, 0] = threshold[:, None, None] + 0.5
    n = 8 * (2 * (p // 16) + p % 2) + (p // 2) % 8
    labels = (n // 8 + 5 * (n % 8)) % 8
    math = np.repeat(np.eye(8)[labels, None], 20, axis=1)
    raw = {
        "layer": np.ones(32, dtype=np.int64),
        "cosine": cosine,
        "slots": slots,
        "actualRoute": actual,
        "scores": scores,
        "mathScores": math,
        "arithmetic": labels,
    }
    return raw, policy.policy(scores, math, cosine, median)


class TwoSlotVerifyTest(unittest.TestCase):
    def setUp(self):
        self.obs, self.ep, self.truth = example()
        self.raw, self.lock = capture(self.ep, self.truth, 0)
        self.direct = np.zeros((2, 64, 2, 4), dtype=np.int64)

    def audit(self):
        return verify.audit(
            self.raw, self.ep, self.lock, self.direct[0], self.truth, 0
        )[0]

    def test_two_model_replay_and_changed_symbols(self):
        second, lock = capture(self.ep, self.truth, 1)
        both = {k: np.stack([v, lock[k]]) for k, v in self.lock.items()}
        score = scoring.summarize(
            [self.raw, second], self.ep["choice"], both, self.direct, self.truth
        )
        panels = dict(
            enumerate([self.obs, self.ep, self.raw, second, both, score], 8904)
        )
        panels.update(
            {8894: self.obs, 8895: self.ep, 8898: {"pred": self.direct[:, :, None]}}
        )
        with (
            patch.object(data, "read", side_effect=panels.__getitem__),
            patch.object(data, "PINS", {k: str(k) for k in panels}),
            patch.object(verify.valve, "read", side_effect=panels.__getitem__),
            patch.object(data, "labels", return_value=self.truth),
        ):
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8910)
            np.testing.assert_array_equal(result["passed"], True)
            np.testing.assert_array_equal(result["unique"], True)
            np.testing.assert_array_equal(result["maxCosError"], 0)
            self.obs["symbols"][0] = self.obs["symbols"][1]
            with self.assertRaisesRegex(AssertionError, "symbols"):
                verify.report()

    def test_independent_flags_joint_counts_and_common_cut(self):
        row = self.audit()
        np.testing.assert_array_equal(row["routeHits"], 256)
        self.assertEqual(row["opposite"][0], 512)
        self.assertEqual(row["opposite"][3], 256)
        self.assertEqual(row["joint"][0], 512)
        self.assertEqual(row["conflictJoint"][0], 256)
        self.assertEqual(row["otherChanged"][0], 0)
        self.assertEqual(row["otherChanged"][3], 256)
        self.assertEqual(row["sportsChanged"], 0)
        self.assertEqual(row["flipMatch"], 256)
        np.testing.assert_array_equal(self.lock["pred"][:, 1], 0)
        np.testing.assert_array_equal(self.lock["common"][:, 1], 1)

    def test_externally_forced_and_swapped_are_distinct_from_raw_cosine(self):
        for k in (9, 13):
            with self.subTest(state=k):
                self.raw["actualRoute"][0, k, 1] ^= 1
                with self.assertRaisesRegex(AssertionError, "actualRoute"):
                    self.audit()
                self.raw["actualRoute"][0, k, 1] ^= 1

    def test_duplicate_cache_must_be_identical_even_if_cosine_does_not_change(self):
        for k in (10, 14, 17, 18, 19):
            with self.subTest(state=k):
                self.raw["slots"][0, k] *= 2
                with self.assertRaises(AssertionError):
                    self.audit()
                self.raw["slots"][0, k] /= 2

    def test_cosine_and_layer(self):
        self.raw["cosine"][0, 0, 0, 0] -= 0.001
        with self.assertRaisesRegex(AssertionError, "cosine"):
            self.audit()
        self.raw["layer"][0] = 0
        with self.assertRaisesRegex(ValueError, "layer"):
            self.audit()

    def test_restore_compares_rebuilt_observed_answers(self):
        self.raw["scores"][0, 19, 0, 0, 0] += (
            1 if self.lock["rebuild"][0, 2, 0] == 0 else -1
        )
        self.lock["rebuild"][0, 2, 0] ^= 1
        row = self.audit()
        self.assertEqual(row["restoredMatch"], 255)
        self.assertFalse(row["passed"])
