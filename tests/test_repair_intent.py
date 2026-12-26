"""Paired intent isolation and direct reference checks."""

import unittest

import numpy as np
import rtm_repair_intent_outcome as out
from test_repair_intent_reference import reference

score = out.score
p = out.p


class IntentTests(unittest.TestCase):
    def test_key_round_trip_and_balanced_training(self):
        _, a = p.data.report()
        b = p.io.load(p.data.previous.DEST, p.PINS[6462])
        ix, f = score.key(a, b)
        np.testing.assert_array_equal(a["index"][ix], np.tile(np.arange(48), (2, 1)))
        np.testing.assert_array_equal(np.bincount(f), np.repeat(4, 12))
        self.assertNotIn("target", a)
        a["text"][ix[0, 0]] = a["text"][ix[1, 0]]
        with self.assertRaises(ValueError):
            score.key(a, b)

    def test_paired_rates_and_gates(self):
        gate = np.array([[1, 1, 1, 0], [0, 1, 0, 1]], dtype=bool)
        np.testing.assert_allclose(score.rates(gate), [0.75, 0.5, 0.5, 0.625])
        self.assertTrue(score.passed(np.array([0.75, 0.05, 0.7, 0.85]), 0))
        self.assertFalse(score.passed(np.array([0.75, 0.05, 0.7, 0.85]), 1))
        self.assertFalse(score.passed(np.ones(4), 0))

    def test_unseen_rows_do_not_change_coefficients(self):
        rng = np.random.default_rng(80)
        a = rng.normal(size=(120, 10))
        y = np.tile([-1, 1], 48)
        hold = np.arange(96) % 7 == 0
        _, coef = p.fitparts([a], y, ~hold)
        a[np.flatnonzero(hold)] += 400
        y[hold] *= -1
        a[96:] -= 700
        np.testing.assert_allclose(
            p.fitparts([a], y, ~hold)[1], coef, rtol=0, atol=1e-14
        )

    def test_cutoff_excludes_all_training_false_opens(self):
        rng = np.random.default_rng(81)
        y = np.tile([-1, 1], 48)
        x = rng.normal(size=(110, 12))
        fold = np.repeat(np.arange(12), 8)
        cutoff, oof = p.cutoff([x], y, fold)
        self.assertGreaterEqual(cutoff, 0)
        self.assertFalse((oof[y < 0] > cutoff).any())
        y[:8] *= -1
        np.testing.assert_allclose(p.cutoff([x], y, fold)[1][:8], oof[:8])

    def test_ties_and_swapped_answers(self):
        a = np.array([[[0.0, 1.0], [0.0, 1.0]], [[2.0, 3.0], [1.0, 3.0]]])
        np.testing.assert_array_equal(p.sign(a), [0, 1])
        np.testing.assert_array_equal(p.sign(a[:, ::-1]), [0, -1])

    def test_random_signed_histories_match_independent_reference(self):
        rng = np.random.default_rng(82)
        m, s, h, t, g, d = 2, 2, 3, 7, 2, 5
        target = rng.integers(2, size=t, dtype=np.uint8)
        # Four symmetric flips preserve the write-off reward.
        c = rng.uniform(-1, 1, size=(g, d, 1, 2)) * np.array(
            [[1, 1], [-1, 1], [1, -1], [-1, -1]]
        )
        actions = rng.integers(-1, 2, size=(m, s, h, t, g, d, 4), dtype=np.int8)
        off = rng.integers(-1, 2, size=(m, 2, t), dtype=np.int8)
        gate = rng.random((m, 2, 2, t)) > 0.5
        by_ticket = out.old.scores(actions, target, c)[1]
        pred = out.evaluate(
            gate, by_ticket, out.summarize(actions, off, target), off, target
        )
        for j, k, i, r in np.ndindex(m, 2, s, h):
            want = reference(actions[j, i, r], off[j], gate[j, k], target, c)
            np.testing.assert_allclose(pred[j, k, i, r], want, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            out.mixture(gate)[:, -1].mean((1, 2)), gate[:, 0].mean((1, 2))
        )

    def test_best_direct_is_reselected_under_each_gate(self):
        x = np.zeros((2, 3, 2, 43, 2, 4))
        x[:, :, :, :, :, 0] = 0.63
        x[:, :, :, 0, :, 0] = 0.68
        x[0, 1, 1, 32, 1, 0] = 0.69
        x[0, 0, 1, 0, 0, 3] = 0.001
        res = out.verdict(x)
        self.assertEqual(np.count_nonzero(~res["useful"]), 1)
        self.assertEqual(np.count_nonzero(~res["unique"]), 1)
        self.assertFalse(res["unique"][0, 1, 1, 1])
