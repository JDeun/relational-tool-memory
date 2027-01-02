"""Synthetic checks of the independent graded policy and ledger accounting."""

import unittest

import numpy as np
import rtm_repair_memodaygradegate_verify as audit
from rtm_repair_memodayfocuspair_data import edges, labels
from rtm_repair_memodaygradegate_transfer import transfer

eq = np.testing.assert_array_equal


class GradedAudit(unittest.TestCase):
    def test_magnitude_and_zero(self):
        ref = np.full((10, 9, 16, 16), 2.0)
        ref[7] = -1
        ref[0] = 7
        ref[5, 0] = 0
        ref[6, 0] = 4
        margin = np.zeros((16, 16))
        margin[:2] = [-2], [2]
        q, scores = audit.reconstruct(ref, margin)
        eq(q[:, 0], [0, 1] + [0.5] * 14)
        eq(scores[0, 0, :, 0], [2, -1] + [0.5] * 14)
        eq(scores[0, 4], 2)
        eq(scores[1], 7)
        eq(scores[3, 0, :, 0], [2, -2] + [0] * 14)
        eq(scores[4, 0], 2)
        eq(scores[3, 6], 2)
        eq(scores[7, 0], 0.5)
        eq(scores[8], scores[0, ::-1])
        eq(scores[9], scores[0])

    def test_ledger_axis_and_prior(self):
        rng = np.random.default_rng(129)
        n = 5
        index = edges(123)
        scores = rng.normal(size=(2, 10, 9, 16, 16))
        old = rng.choice([-1, 1], size=(n, 32))
        truth = rng.choice([-1, 1], size=(n, 2, 32))
        probs = rng.random((n, 2, 2, 4, 32))
        bank = {"old": old, "truth": truth, "prob": np.tile(probs, (1, 1, 2, 1, 1))}
        for key in ("site", "ledger", "reply"):
            bank[key] = np.zeros((n, 2, 4, 4, 8), np.int8)
        result = transfer(scores, index, bank, np.ones(2, bool))
        hits, context = audit.ledger_counts(
            labels(index).reshape(16, 16, 2), scores, old, truth, result["tick"]
        )
        eq(hits, result["hits"])
        eq(context, result["context"])
        eq(hits[:, 0, 9], hits[:, 3, 9])

    def test_primary_thresholds(self):
        s = {
            "gain": np.full((2, 3, 2, 10), 8.0),
            "ci": np.ones((2, 3, 2, 10, 2)),
            "restored": np.asarray(True),
            "improved": np.asarray([True, False]),
            "superior": np.asarray([True, False]),
        }
        s["gain"][0, 0, 1, 1] = -1
        s["gain"][1, 0, 1, 1] = -1.01
        audit.check_primary(s, np.ones(2, bool))
        s["ci"][0, 0, 0, 4, 0] = 0
        with self.assertRaises(AssertionError):
            audit.check_primary(s, np.ones(2, bool))
        s["superior"][0] = False
        audit.check_primary(s, np.ones(2, bool))
        with self.assertRaises(AssertionError):
            audit.check_primary(s, np.zeros(2, bool))
