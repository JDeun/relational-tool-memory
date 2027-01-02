"""Artificial target and reference histories for R9504 and R9506."""

import unittest

import numpy as np
from rtm_repair_memodayfocuspair_data import edges, labels
from rtm_repair_memodayknown_score import evaluate, gates, paired
from rtm_repair_memodayknown_transfer import ticks, transfer, verify

eq = np.testing.assert_array_equal


class KnownScore(unittest.TestCase):
    def test_read_counts_ties_and_restoration(self):
        old = np.ones((4, 32), np.int8)
        truth = np.stack((old, -old), axis=1)
        bank = {"old": old, "truth": truth}
        shape = (4, 3, 2, 4, 3)
        prob = np.full((*shape, 32), 0.5)
        prob[:, :, 1, 1::2, 0, :2] = 1
        prob[:, :, 1, 1::2, 1, :1] = 1
        site = np.zeros((*shape, 8), np.int8)
        site[:, :, :, :, 0, :3] = np.arange(32, 35)
        raw = {
            "site": site,
            "reply": np.ones_like(site),
            "prob": prob,
            "ns": np.broadcast_to([1200, 900], (*shape, 2)),
        }
        theory = {"exact": np.array(["25", "26", "2601/100"]), "best": np.asarray(1)}
        s = evaluate(theory, bank, raw)
        eq(s["hits"][0, 0, 1, 1], [2, 1, 0])
        eq(s["mean"][0], [17, 16.5, 16])
        eq(s["brier"][0], 0.25 - np.arange(2, -1, -1) / 256)
        eq(s["refs"][0], [3, 0, 0])
        np.testing.assert_allclose(s["cost"][0, 0], [1.2, 1.2, 1.2, 0.9])
        self.assertTrue(s["restored"] and s["useful"] and s["adaptive"] and s["robust"])
        site[0, 0, 0, 3, 0, 0] = 0
        s = evaluate(theory, bank, raw)
        self.assertFalse(
            any(s[k] for k in ("restored", "useful", "adaptive", "robust"))
        )
        prob.flat[0] = np.nan
        with self.assertRaises(ValueError):
            evaluate(theory, bank, raw)

    def test_twins_are_paired(self):
        a = np.full((4, 3, 2, 3), 16)
        a[:, :, 0, 0] = 4
        a[:, :, 1, 0] = 30
        mean, gain, ci = paired(a)
        eq(mean[0], [17, 16, 16])
        eq(gain, 1)
        eq(ci, 1)

    def test_mismatch_gate(self):
        gain = np.array([[0.01, 0.5], [0, -0.1], [0, -0.11]])
        ci = np.ones((3, 2, 2))
        eq(gates(gain[0], gain, ci, True), [True, True, False])
        gain[2, 1] = -0.1
        ci[0, 0, 0] = 0
        eq(gates(gain[0], gain, ci, True), [True, False, True])

    def test_round_half_even_and_old_sign(self):
        old = np.tile([-1, 1], (2, 16))
        p = np.zeros((2, 3, 2, 3, 32))
        p[0] = 1 / 16
        p[1] = 3 / 16
        eq(ticks(old, p)[:, 0, 0, 0, :2], [[0, 8], [2, 6]])

    def test_frozen_scores_recover_facts_and_ignore_truth_at_selection(self):
        idx = edges(42)
        f = labels(idx).reshape(16, 16, 2)
        old = np.ones((2, 32), np.int8)
        truth = np.stack([old, -old], axis=1)
        p = np.zeros((2, 3, 2, 3, 32))
        p[:, :, 1, 0] = 1
        scores = np.zeros((2, 10, 9, 16, 16))
        scores[:, :, 0] = 2 * f[..., 1] - 1
        scores[:, :, 8] = 2 * f[..., 0] - 1
        out = transfer(scores, idx, old, p, truth)
        eq(out["hits"][:, :, 0, 0], 512)
        eq(out["hits"][:, :, 0, 9, :, 1], 256)
        eq(out["gain"][:, :, :, 0], 128)
        eq(out["gain"][:, :, :, 9], 0)
        eq(out["tick"], transfer(scores, idx, old, p, -truth)["tick"])
        out["hits"].flat[0] -= 1
        with self.assertRaises(AssertionError):
            verify(scores, idx, old, p, truth, out["hits"])
