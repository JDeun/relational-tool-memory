"""Synthetic controls for the independent R9539 audit."""

import unittest

import numpy as np
import rtm_repair_memodayclausegate_verify as audit
from rtm_repair_memodayfocuspair_data import edges

eq = np.testing.assert_array_equal


class ClauseAudit(unittest.TestCase):
    def test_cues(self):
        a, b = "Blue cat!\t Red.", "Green cat? Red."
        self.assertEqual(audit.cue("BLUE", a, b), 1)
        self.assertEqual(audit.cue("Red", a, b), -1)
        self.assertEqual(audit.cue("other", a, b), 0)
        self.assertEqual(audit.cue("BLUE", a, a), 0)
        self.assertEqual(audit.cue("BLUE", a, "Green! White."), 0)
        self.assertEqual(audit.cue("BLUE", a, "Green! Red. White."), 0)
        self.assertEqual(audit.cue("식당", "날씨. 식당!", "날씨. 도서관!"), 1)
        self.assertEqual(audit.pairs("Aa A, a1"), {("a", "a"), ("a", "1")})

    def test_defer_and_tamper(self):
        panel = {
            "index": edges(951801),
            "questions": np.full(64, "test"),
            "reports": np.full((64, 4), "malformed"),
        }
        margin = np.zeros((2, 16, 16))
        margin[0] = 1
        hint = np.zeros((16, 16), np.int8)
        use = margin > 0
        eq(audit.routing(panel, margin, 951801, hint, use), 0.5)
        use[1, 0, 0] = True
        with self.assertRaises(AssertionError):
            audit.routing(panel, margin, 951801, hint, use)
        hint[0, 0] = 1
        with self.assertRaises(AssertionError):
            audit.routing(panel, margin, 951801, hint, use)

    def test_score_paths(self):
        ref = np.full((10, 9, 16, 16), 2.0)
        ref[0] = -4
        ref[7, 0] = -1
        ref[5, 0] = 1
        tail = np.full((9, 16, 16), -5.0)
        tail[0, 0, 1] = 0
        use = np.ones((16, 16), bool)
        use[0, 0] = False
        scores = audit.reroute(ref, tail, use)
        eq(scores[0, 0, 0, :3], [2, -1, -1])
        eq(scores[3, 0, 0, :3], [2, -1, -1])
        eq(scores[4], 2)
        eq(scores[7, 0, 0, :3], [2, 2, -5])
        eq(scores[7, 4], 2)
        eq(scores[1], ref[0])
        eq(scores[5:7], ref[5:7])
        eq(scores[8], scores[0, ::-1])
        eq(scores[9], scores[0])

    def test_gate_thresholds(self):
        s = {
            "gain": np.full((2, 3, 2, 10), 8.0),
            "ci": np.ones((2, 3, 2, 10, 2)),
            "accuracy": np.broadcast_to([0.6, 0.7], (2, 2, 2)).copy(),
            "restored": np.asarray(True),
            "improved": np.array([True, False]),
            "superior": np.array([True, False]),
        }
        hooks = np.ones(2, bool)
        s["accuracy"][0, 1] = 0.6
        s["gain"][0, 0, 1, 1] = -1
        audit.check_gates(s, hooks)
        s["accuracy"][1, 0, 1] = 0.699
        with self.assertRaises(AssertionError):
            audit.check_gates(s, hooks)
        s["accuracy"][1, 0, 1] = 0.7
        s["ci"][0, 0, 0, 3, 0] = 0
        s["superior"][0] = False
        audit.check_gates(s, hooks)
        with self.assertRaises(AssertionError):
            audit.check_gates(s, ~hooks)
