"""Checks for time-independent queue replay and live intervention bookkeeping."""

import unittest

import numpy as np
import rtm_repair_memodayselect_policy as policy
import rtm_repair_memodayselect_score as score
import rtm_repair_memodayselect_verify as verify
from rtm_repair_memodayrank_grade import grade, recount
from test_repair_memodayselect_recount import panel


class QueueSensitivity(unittest.TestCase):
    def test_compare_alternative_arrivals(self):
        raw, pairs, signs = panel()
        first, second = policy.readers(raw, signs)
        pred, mask = policy.decisions(first, second, raw["off"], raw["values"], pairs)
        target = pairs.T[np.arange(256) % 2]
        rows = score.arrival(first, pred, target)
        np.testing.assert_array_equal(rows, verify.queues(first, pred, target))
        ix = np.random.default_rng(858904).permutation(256)
        shuffled, _ = policy.decisions(
            first[:, :, ix],
            second[:, :, ix],
            raw["off"][:, ix],
            raw["values"][:, ix],
            pairs,
        )
        np.testing.assert_array_equal(
            rows[0], (shuffled[:, score.CHOICES] == target[ix]).mean((0, 2, 3))
        )
        fields = score.flips(pred, target)
        np.testing.assert_array_equal(
            fields["finalWrong"],
            fields["singleWrong"] - fields["fixed"] + fields["broken"],
        )
        self.assertEqual(mask[:, 0].sum(), 192)
        pred = np.stack([pred, pred])
        rates = grade(pred, pairs, ix, seed=858903)
        audit = recount(pred, pairs, ix, seed=858903)
        for k, v in rates.items():
            np.testing.assert_allclose(v, audit[k], atol=1e-11, rtol=1e-12)

    def test_live_and_wrong_evidence_are_distinguished(self):
        raw, pairs, _ = panel()
        wrong = pairs.copy()
        wrong[:, 1] = (wrong[:, 1] + 1) % 8
        episodes = {"test": pairs, "wrong": wrong, "restored": pairs}
        r = np.arange(120)
        p, o = r * 256 // 120, r % 32
        raw["sample"] = 32 * p + o
        raw["firstLogits"] = np.zeros((3, 256, 8))
        raw["dualLogits"] = np.zeros((3, 2, 256, 8))
        raw["live"] = np.zeros((3, 4, 120, 8))
        raw["values"] = np.broadcast_to(np.eye(8), (3, 256, 8, 8))
        raw["receipt"] = np.empty((3, 2, 256, 32, 8))
        raw["single"][:, 0] = 1
        raw["dual"][:, 0] = -1
        for j in range(3):
            schedule = raw["selected"][j].astype(int)
            raw["live"][j, 3] = np.eye(8)[pairs[o, schedule[p]]]
            for i, days in enumerate([wrong, pairs]):
                raw["receipt"][j, i] = np.eye(8)[days.T[schedule]]
        self.assertTrue(all(not v.any() for v in verify.live(raw, episodes).values()))
        raw["receipt"][:, 1] = raw["receipt"][:, 0]
        raw["live"][1, 0, 10, 4] = 1
        chk = verify.live(raw, episodes)
        np.testing.assert_array_equal(chk["receiptChanges"][:, 1], [2048] * 3)
        self.assertEqual(chk["liveChanges"].sum(), 1)
