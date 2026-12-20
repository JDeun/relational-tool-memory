import json
import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_source_writer_score as m


class WriterScore(unittest.TestCase):
    def setUp(self):
        cells = (3, 3, 4, 4, 64)
        self.laws = np.broadcast_to(1 / (2673 * 6), (3, 4, 4, 2673, 3, 2))
        self.pairs = np.broadcast_to([0, 16], (3, 4, 4, 64, 128, 2))
        self.params = np.broadcast_to([0.5, 0.1, 0.3], (*cells, 3))
        self.actual = np.full((4, 2), [0.1, 0.3])
        self.recent = np.full((3, 2673), 0.4)
        self.old = np.broadcast_to(np.arange(7)[None, :, None] / 8, (3, 7, 2673))
        self.new = np.zeros((3, 6, 2673, 4))
        self.new[..., 0] = np.arange(6)[None, :, None] / 10 + 0.1
        self.prior = np.full((*cells, 3), 0.25)
        self.baseline = np.full((*cells, 8, 3), 0.25)
        self.scores = self.baseline.copy()
        self.scores[..., 0, :2] = 0.21875
        self.index = np.full((*cells, 7), 4, dtype=np.int8)
        self.estimates = np.broadcast_to([1, 0.25, 0, 0.25], (*cells, 7, 4))

    def panel(self):
        # Exercise replacement and real R5654 comparison gates without any rollout.
        with patch.object(
            m.adjusted,
            "evaluate",
            return_value=(self.scores, self.index, self.estimates),
        ) as run:
            doc, raw = m.evaluate(
                self.laws,
                self.pairs,
                self.params,
                self.actual,
                0.0015,
                self.recent,
                self.old,
                self.new,
                self.prior,
                self.baseline,
            )
        run.assert_called_once()
        self.assertIs(run.call_args.args[5], self.recent)
        mixed = run.call_args.args[6]
        np.testing.assert_array_equal(mixed[:, :4], self.new[:, :4, :, 0])
        np.testing.assert_array_equal(mixed[:, 4:], self.old[:, 4:])
        return doc, raw

    def test_frozen_controls_and_paired_outputs(self):
        self.scores[..., 0, 2] = 1
        self.scores[2, 1, :, :, 0, 0, 1] = 0.25
        doc, raw = self.panel()
        json.dumps(doc, allow_nan=False)
        self.assertTrue(doc["improved"])
        self.assertTrue(doc["transfer"])
        self.assertTrue(doc["unique"])
        self.assertEqual(doc["pairedCounts"][2][1], 63)
        self.assertEqual(doc["controlError"], 0)
        self.assertEqual(doc["oldHidden"][2], [0.25] * 3)
        self.assertEqual(doc["newHidden"][0], [0.21875, 0.21875, 1])
        self.assertEqual(doc["seedDelta"][2][1], [1 / 32, 63 / (32 * 64)])
        self.assertEqual(raw["paired"].shape, (3, 3, 64))
        self.assertEqual(raw["flags"].shape, (3, 3, 64, 5))
        self.assertIs(raw["scores"], self.scores)
        self.assertIs(raw["index"], self.index)
        self.assertIs(raw["estimates"], self.estimates)
        np.testing.assert_array_equal(
            raw["seedDelta"], raw["vsOriginal"][..., 0, :].mean(2)
        )

    def test_strict_improvement_is_separate_from_transfer(self):
        self.baseline[0, 2, ..., 0, 0] = 0.21875
        doc, raw = self.panel()
        self.assertFalse(doc["improved"])
        self.assertFalse(raw["seedImproved"][0, 2])
        self.assertEqual(doc["pairedCounts"][0][2], 0)
        self.assertTrue(doc["unique"])
        self.baseline.fill(0.25)
        self.scores[1, 0, 2, 0, :5, 0, 1] = 0.26
        doc, _ = self.panel()
        self.assertTrue(doc["improved"])
        self.assertFalse(doc["transfer"])
        self.assertFalse(doc["unique"])

    def test_require_all_control_scores_to_match(self):
        for i in (4, 5, 6, 7):
            with self.subTest(control=i):
                self.scores[1, 1, 0, 3, 5, i, 2] += 2e-12
                with self.assertRaises(AssertionError):
                    self.panel()
                self.scores[1, 1, 0, 3, 5, i, 2] = 0.25

    def test_reject_unmatched_inputs(self):
        self.new = self.new[:, :4]
        with self.assertRaises(ValueError):
            self.panel()


if __name__ == "__main__":
    unittest.main()
