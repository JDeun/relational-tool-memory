"""Synthetic checks of the independent R9505 transcript audit."""

import unittest
from fractions import Fraction

import numpy as np
import rtm_repair_memodayknown_verify as audit


class KnownAudit(unittest.TestCase):
    def test_control_information_and_ties(self):
        self.assertEqual(audit.posterior(0, 0), (13 / 64, 3 / 158, 1 / 2))
        self.assertLess(audit.posterior(1, 1)[2], 0.5)
        self.assertGreater(audit.posterior(1, 0)[2], 0.5)
        self.assertEqual(audit.posterior(3, 2)[1], 3 / 158)

    def test_zero_targets_and_zero_controls(self):
        values, actions = audit.optimum()
        self.assertEqual(values[0], Fraction(51, 2))
        self.assertEqual(values[8], values[0])
        self.assertEqual(values[1] - values[0], Fraction(7 * 352 * 11, 2 * 1024 * 32))
        self.assertGreaterEqual(values[-1], max(values[:-1]))
        # With no conflicts and just one read left both actions give zero excess.
        self.assertFalse(actions[7, 0, 0, 0])
        self.assertTrue(actions[7, 1, 0, 0])

    def test_prefix_replay_and_corruption(self):
        bank = {
            key: np.ones(shape, dtype=np.int8)
            for key, shape in (
                ("old", (1, 32)),
                ("truth", (1, 2, 32)),
                ("target", (1, 2, 32)),
                ("reference", (1, 3, 2, 8)),
            )
        }
        bank["order"] = np.arange(32)[None]
        shape = (1, 3, 2, 4, 3)
        raw = {
            "site": np.broadcast_to(np.arange(8), shape + (8,)).copy(),
            "reply": np.ones(shape + (8,)),
            "prob": np.full(shape + (32,), 13 / 64),
        }
        raw["prob"][..., :8] = 3 / 158
        actions = {(i, 0, 0, 0): False for i in range(8)}
        audit.replay(bank, raw, actions, 0)
        for key in ("site", "reply", "prob"):
            # Preserve the phase equality so replay must catch the error.
            broken = {**raw, key: raw[key].copy()}
            broken[key][..., 0] += 1
            with self.assertRaises(AssertionError):
                audit.replay(bank, broken, actions, 0)
        raw["prob"][0, 0, 0, 3, 0, 0] = 0
        with self.assertRaises(AssertionError):
            audit.replay(bank, raw, actions, 0)

    def test_synthetic_scores_detect_bad_timing(self):
        # No flips or differences on this synthetic one-history panel.
        bank = {"old": np.ones((1, 32)), "truth": np.ones((1, 2, 32))}
        shape = (1, 3, 2, 4, 3)
        raw = {
            "prob": np.zeros(shape + (32,)),
            "site": np.zeros(shape + (8,)),
            "ns": np.full(shape + (2,), 2000),
        }
        score = {
            "hits": np.full(shape, 32),
            "mean": np.full((3, 3), 32),
            "brier": np.zeros((3, 3)),
            "refs": np.zeros((3, 3)),
            "gain": np.zeros((3, 2)),
            "ci": np.zeros((3, 2, 2)),
            "theoryGain": np.zeros(2),
            "cost": np.full((3, 3, 4), 2),
            "restored": True,
            "useful": False,
            "adaptive": False,
            "robust": False,
        }
        audit.scores(bank, raw, score, [0] * 10, 0)
        score["cost"][1, 0, 2] = 1
        with self.assertRaises(AssertionError):
            audit.scores(bank, raw, score, [0] * 10, 0)
