"""End-to-end synthetic treatment of orientation, evidence edits and efficiency gates."""

import unittest

import numpy as np
from rtm_repair_memodaymirror_score import decisions, panel
from rtm_repair_memodaymirror_verify import assess, replay


def make():
    # Four appearances of each canonical pair. First and last trust the episode.
    score = np.tile(np.array([1.0, -1.0, -1.0, 1.0]), (3, 64))
    spread = np.broadcast_to(score.reshape(3, 32, 1, 8), (3, 32, 4, 8)).copy()
    choices = np.tile(np.eye(8), (3, 256, 1, 1))
    hot = (score < 0).astype(np.int64)
    raw = {
        "margin": score,
        "linear": score,
        "timedMargin": spread,
        "timedOrder": np.zeros((3, 32, 8), dtype=np.int64),
        "timedPred": (spread < 0).astype(np.int64),
        "values": choices,
        "hotValues": choices.copy(),
        "off": np.zeros((256, 8)),
        "repairCalls": np.full(3, 1536),
        "hotPred": np.stack([hot, hot * 2, hot], axis=1),
        "hotMargin": np.tile(score[:, None], (1, 3, 1)),
        "general": np.zeros((3, 120, 4)),
    }
    ep = {
        k: np.tile([0, i], (32, 1))
        for k, i in (("test", 1), ("wrong", 2), ("restored", 1))
    }
    return raw, ep


class TestScoring(unittest.TestCase):
    def test_factual_changes(self):
        raw, ep = make()
        a = panel(raw, ep, np.arange(256) // 4 * 4)
        other = replay(raw, ep, np.arange(256))
        for k, x in other.items():
            np.testing.assert_array_equal(x, a[k])
        self.assertTrue((a["changed"] == 128).all())
        self.assertFalse(a["restorationDiff"].any())
        self.assertFalse(a["prediction"][:, 5].any())
        self.assertEqual(a["prediction"][:, 0].sum(), 3 * 128 * 32)

    def test_receipt_and_margin_failures(self):
        raw, ep = make()
        raw["hotPred"][0, 2, 4] = 7
        raw["timedMargin"][1, 15, 2, 3] = -2
        raw["hotValues"][2, 2, 1, 2] = 2
        a = panel(raw, ep, np.arange(256) // 4 * 4)
        self.assertEqual(a["receiptDiff"][0, 2], 1)
        self.assertEqual(a["signDiff"][1, 2], 1)
        self.assertEqual(a["dateDiff"][2, 0], 32)
        self.assertEqual(a["matchedDiff"][2, 0], 1)
        for k, x in replay(raw, ep, np.arange(256)).items():
            np.testing.assert_array_equal(x, a[k])

    def test_all_seeds_required(self):
        s = {
            k: np.zeros((2, 3))
            for k in ("receiptDiff", "receiptSignDiff", "restorationDiff", "disabled")
        }
        s.update(
            cost_valid=np.ones((2, 3, 4), dtype=bool),
            directClose=np.ones(2, dtype=bool),
        )
        for k in ("cost_wallSum", "cost_joulesPerCorrect"):
            s[k] = np.tile(np.array([8.0, 10.0, 10.0, 10.0]), (2, 3, 1))
        s.update(decisions(s))
        self.assertTrue(s["reused"].all() and s["efficient"].all())
        assess(s)
        s["cost_wallSum"][1, 2, 1] = 8.0
        s["cost_joulesPerCorrect"][0, 1, 2] = 8.0
        s.update(decisions(s))
        np.testing.assert_array_equal(s["reused"], [True, False])
        np.testing.assert_array_equal(s["efficient"], [False, True])
        assess(s)
        s["restorationDiff"][1, 1] = 1
        s["cost_valid"][0, 1, 0] = False
        s.update(decisions(s))
        self.assertFalse(
            s["preserved"].any() or s["reused"].any() or s["efficient"].any()
        )
        assess(s)
