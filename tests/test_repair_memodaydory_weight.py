"""Synthetic leave-one-context-out checks for question-conditioned features."""

import unittest

import numpy as np
import rtm_repair_memodaydory_weight as w
from rtm_repair_memodaydory_weightcheck import check
from rtm_repair_memodaydory_weightscore import evaluate


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def synthetic():
    rng = np.random.default_rng(527)
    width = 13

    def features():
        u = unit(rng.normal(size=(2, 16, width)))
        r = unit(rng.normal(size=(2, 8, width)))
        r = np.stack((r, -r), axis=2).reshape(u.shape)
        return np.concatenate((u, r, np.ones((2, 16, 1))), axis=-1).astype(np.float32)

    train = {
        "x": features(),
        "z": features(),
        "pre": rng.normal(size=(2, 16, width)).astype(np.float32),
        "base": rng.normal(size=(2, 16)).astype(np.float32),
    }
    y = np.tile(np.array([0, 1, 1, 0], dtype=np.float32), 4)
    return train, y


class QuestionWeights(unittest.TestCase):
    def setUp(self):
        self.train, self.y = synthetic()
        self.x = self.train["x"][0].astype(np.float64)
        self.use = np.arange(16) // 4 != 2

    def test_reweight_then_normalize(self):
        d = self.train["pre"].shape[-1]
        x = self.x
        x[:, :d] = unit(x[:, :d])
        x[:, d:-1] = unit(x[:, d:-1])
        before = x.copy()
        q = unit(x[::2, :d] + x[1::2, :d])
        common = unit(q[self.use[::2]].sum(0))
        np.testing.assert_array_equal(w.transform(x, self.use, "plain"), x)
        for mode in ("common", "question"):
            result = w.transform(x, self.use, mode)
            expected = x.copy()
            for row in range(16):
                direction = q[row // 2] if mode == "question" else common
                scaled = x[row, d:-1] * (1 + np.sqrt(d) * np.abs(direction))
                expected[row, d:-1] = unit(scaled)
            np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)
            relation = result[:, d:-1]
            np.testing.assert_allclose(np.linalg.norm(relation, axis=1), 1.0)
            np.testing.assert_allclose(relation[::2], -relation[1::2])
            self.assertGreater(np.linalg.norm(relation - x[:, d:-1]), 0.01)
        np.testing.assert_array_equal(before, x)

    def test_common_ignores_held_context(self):
        d = self.train["pre"].shape[-1]
        altered = self.x.copy()
        altered[~self.use, :d] = np.eye(d)[0]
        before = w.transform(self.x, self.use, "common")
        after = w.transform(altered, self.use, "common")
        np.testing.assert_array_equal(before[:, d:], after[:, d:])
        original = w.transform(self.x, self.use, "question")
        changed = w.transform(altered, self.use, "question")
        np.testing.assert_array_equal(original[self.use], changed[self.use])
        self.assertFalse(np.allclose(original[~self.use, d:], changed[~self.use, d:]))

    def test_omitted_answers_cannot_change_their_predictions(self):
        baseline = w.predict(self.train, self.y)
        self.assertEqual(baseline.shape, (2, 3, 3, 16))
        self.assertEqual(baseline.dtype, np.float64)
        self.assertTrue(np.isfinite(baseline).all())
        for j in range(4):
            omit = np.arange(16) // 4 == j
            changed = self.y.copy()
            changed[omit] = 1 - changed[omit]
            alternate = w.predict(self.train, changed)
            np.testing.assert_array_equal(alternate[..., omit], baseline[..., omit])
            self.assertFalse(np.allclose(alternate[..., ~omit], baseline[..., ~omit]))

    def test_pair_permutations(self):
        expected = w.predict(self.train, self.y)
        order = np.arange(16).reshape(4, 2, 2)
        for perm in (order[:, ::-1], order[:, :, ::-1], order[[3, 1, 0, 2]]):
            idx = perm.ravel()
            train = {key: x[:, idx] for key, x in self.train.items()}
            actual = w.predict(train, self.y[idx])
            np.testing.assert_allclose(actual, expected[..., idx], rtol=1e-6, atol=1e-6)

    def test_cancelled_query_and_broken_pair(self):
        d = self.train["pre"].shape[-1]
        self.x[1, :d] = -self.x[0, :d]
        result = w.transform(self.x, self.use, "question")
        np.testing.assert_allclose(result[:2, d:-1], unit(self.x[:2, d:-1]))
        use = self.use.copy()
        use[[1, 9]] = ~use[[1, 9]]
        with self.assertRaises(ValueError):
            w.transform(self.x, use, "common")

    def test_both_depths_and_all_controls(self):
        signs = self.y.astype(np.float64) * 2 - 1
        scores = np.tile(signs, (2, 3, 3, 1))
        scores[:, 2, 2] = signs * 2
        report = evaluate(scores, self.y)
        self.assertTrue(report["improved"])
        self.assertTrue(report["beatsDirect"])
        # One lost hit disqualifies an otherwise lower-error prediction.
        missed = scores.copy()
        missed[1, 2, 2, 1] = 0
        result = evaluate(missed, self.y)
        self.assertEqual(result["hits"][1][2][2], 15)
        self.assertFalse(result["improved"])
        self.assertTrue(result["beatsDirect"])
        for depth, path, mode in np.ndindex(2, 2, 3):
            tied = scores.copy()
            tied[depth, path, mode] = signs * 2
            self.assertFalse(evaluate(tied, self.y)["beatsDirect"])
        # A 3.96% reduction with identical signs is too small.
        scores[1, 2, 2] = signs * 1.02
        self.assertFalse(evaluate(scores, self.y)["improved"])

    def test_independent_replay_detects_tamper(self):
        scores = w.predict(self.train, self.y)
        report = evaluate(scores, self.y)
        check(self.train, self.y, scores, report)
        # Re-score the altered predictions too. Independent reconstruction
        # must catch the corruption even when reported metrics agree.
        for path in range(3):
            altered = scores.copy()
            altered[0, path, 2, 7] += 0.25
            matching = evaluate(altered, self.y)
            with (
                self.subTest(path=path),
                self.assertRaises((AssertionError, ValueError)),
            ):
                check(self.train, self.y, altered, matching)
            with self.assertRaises((AssertionError, ValueError)):
                check(self.train, self.y, scores, matching)
