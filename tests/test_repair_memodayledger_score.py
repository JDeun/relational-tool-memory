"""Fabricated paired histories and signed decisions for R9511 and R9513."""

import unittest
from fractions import Fraction as F

import numpy as np
from rtm_repair_memodayfocuspair_data import edges, labels
from rtm_repair_memodayledger_score import evaluate, exact, gates, paired
from rtm_repair_memodayledger_transfer import ticks, transfer

eq = np.testing.assert_array_equal


class LedgerScore(unittest.TestCase):
    def test_closed_form(self):
        # Checking an arbitrary cached site or an unseen one recovers
        # 13/64 locally. Each other cache adds an average information gain.
        shift = F(11, 32)
        _, first, new, cache = exact()
        self.assertEqual(cache, F(51, 2))
        self.assertEqual(new - cache, F(13, 64) + 7 * shift**2 / 2)
        self.assertEqual(first - cache, F(13, 64) + 6 * shift**2 / 2)

    def test_pairs_and_thresholds(self):
        stale = np.full((3, 2, 4), 14)
        stale[:, 0, 0] = 10
        stale[:, 1, 0] = 20
        mean, gain, ci = paired(stale)
        eq(mean, [15, 14, 14, 14])
        eq(gain, 1)
        eq(ci, 1)
        cut = np.array([0.25, 0.25, 0.5])
        self.assertTrue(gates(cut, cut, ci, True))
        self.assertFalse(gates(cut, cut, ci, False))
        ci[2, 0] = 0
        self.assertFalse(gates(cut, cut, ci, True))

    def test_restore(self):
        old = np.ones((3, 32), np.int8)
        bank = {"old": old, "truth": np.stack((old, -old), axis=1)}
        shape = (3, 2, 4, 4)
        p = np.full((*shape, 32), 0.5)
        p[:, 1, 1::2, 0, :2] = 1
        raw = {
            "site": np.zeros((*shape, 8), np.int8),
            "reply": np.ones((*shape, 8), np.int8),
            "ledger": np.zeros((*shape, 8), np.int8),
            "ns": np.broadcast_to([1200, 900], (*shape, 2)),
            "prob": p,
        }
        data = evaluate(bank, raw)
        eq(data["hits"][0, 1, 1], [2, 0, 0, 0])
        eq(data["mean"], [17, 16, 16, 16])
        eq(data["brier"], [0.25 - 1 / 128, 0.25, 0.25, 0.25])
        np.testing.assert_allclose(data["cost"][0], [1.2, 1.2, 1.2, 0.9])
        self.assertTrue(data["restored"])
        raw["ledger"][0, 1, 3, 1, -1] = 1
        self.assertFalse(evaluate(bank, raw)["restored"])
        p.flat[0] = np.nan
        with self.assertRaises(ValueError):
            evaluate(bank, raw)

    def test_orientation_and_priors(self):
        old = np.tile([-1, 1], (2, 16))
        p = np.zeros((2, 2, 4, 32))
        p[0] = 1 / 16
        p[1] = 3 / 16
        eq(ticks(old, p)[:, 0, 0, :2], [[0, 8], [2, 6]])
        idx = edges(42)
        f = labels(idx).reshape(16, 16, 2)
        old.fill(1)
        truth = np.stack([old, -old], axis=1)
        p.fill(0)
        p[:, 1, 0] = 1
        scores = np.zeros((2, 10, 9, 16, 16))
        scores[:, :, 0] = 2 * f[..., 1] - 1
        scores[:, :, 8] = 2 * f[..., 0] - 1
        out = transfer(scores, idx, old, p, truth)
        eq(out["hits"][:, 0, 0], 512)
        eq(out["hits"][:, 0, 9, :, 1], 256)
        eq(out["gain"][:, :, 0], 128)
        eq(out["gain"][:, :, 9], 0)
        eq(out["tick"], transfer(scores, idx, old, p, -truth)["tick"])
