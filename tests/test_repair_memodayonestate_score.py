"""Synthetic scoring tests with no study captures or generated service labels."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayonestate_score as score


def fixture():
    future = np.tile([6, 2], (64, 4, 1))
    choice = np.arange(64) % 2
    source = choice.copy()
    source[-8:] ^= 1
    truth = {
        "source": source,
        "target": np.where(source[:, None], future[..., 1], future[..., 0]),
    }
    pred = np.tile(np.array([2, 6, 2, 6, 2, 0, 0])[:, None], (2, 64, 1, 4))
    pred[:, :, 5] = np.where(choice[:, None], 6, 2)
    pred[:, :, 6] = np.where(choice[:, None], 2, 6)
    native = pred.copy()
    native[:, :, 0] = 6
    native[:, :3, 1] = 2
    native[:, 3, 1, 0] = 2
    contrast = pred[:, :, 1:5].reshape(2, 64, 2, 2, 4).copy()
    contrast[:, :, 1] = contrast[:, :, 1, ::-1].copy()
    lock = {"pred": pred, "native": native, "contrast": contrast}
    raw = []
    for answer in (3, 4):
        scores = np.zeros((64, 7, 8), dtype=np.float32)
        for i, bit in enumerate(choice):
            scores[i, [0, 1 + bit, 4 - bit], answer] = 2
        raw.append({"arithmetic": np.full(64, answer), "mathScores": scores})
    return future, choice, raw, lock, truth


class OneStateScoreTest(unittest.TestCase):
    def test_report_separates_instructions_and_actual_outcomes(self):
        future, choice, raw, lock, truth = fixture()
        pins = {i: str(i) for i in range(8778, 8783)}
        records = [{"future": future}, {"choice": choice}, *raw, lock]
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=lambda n: records[n - 8778]),
            patch.object(score, "labels", return_value=truth) as labels,
        ):
            meta, result = score.report()
        labels.assert_called_once_with(877802)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(result["correctSources"].shape, ())
        self.assertEqual(result["correctSources"], 56)
        np.testing.assert_array_equal(result["target"], truth["target"])
        for model in range(2):
            np.testing.assert_array_equal(
                result["hits"][model], [128, 224, 224, 128, 216, 224, 224, 32, 224]
            )
            np.testing.assert_array_equal(
                result["joint"][model], [0, 256, 256, 0, 243, 256, 256, 0]
            )
            np.testing.assert_array_equal(result["byGroup"][model, 4], [51, 64, 64, 64])
            np.testing.assert_array_equal(result["instructed"][model, 4], [243, 256])
            np.testing.assert_array_equal(result["instructed"][model, 0], [0, 256])
            np.testing.assert_array_equal(result["arithmeticHits"][model], [64, 64, 0])
        np.testing.assert_array_equal(result["byGroup"].sum(-1), result["joint"])
        np.testing.assert_array_equal(result["passed"], [True, True])
        np.testing.assert_array_equal(result["directWin"], [False, False])

    def test_minimum_improvement_and_preservation(self):
        args = fixture()
        raw, lock = args[2:4]
        lock["native"][0, 3, 1, 0] = 6  # Only 12 of 256 orders improve.
        raw[1]["mathScores"][0, 1] = 0
        np.testing.assert_array_equal(score.evaluate(*args)["passed"], [False, True])
        raw[1]["mathScores"][1, 2] = 0
        np.testing.assert_array_equal(score.evaluate(*args)["passed"], [False, False])

    def test_rebuilt_predictions_must_match_even_when_selected_source_is_wrong(self):
        args = fixture()
        pred = args[3]["pred"]
        pred[0, 62, 5, 1] = 6
        pred[1, 63, 6, 0] = 6
        result = score.evaluate(*args)
        np.testing.assert_array_equal(result["damagedMatch"], [255, 256])
        np.testing.assert_array_equal(result["restoredMatch"], [256, 255])
        np.testing.assert_array_equal(result["passed"], [False, False])

    def test_explicit_tolerance_and_source_minimum(self):
        args = fixture()
        pred, native = args[3]["pred"], args[3]["native"]
        native[:, :16, 1] = 2
        # Five or six errors on unselected A, with all rebuilt answers matching.
        pred[:, 17, [1, 5]] = 2
        pred[:, 19, [1, 5], 0] = 2
        pred[1, 19, [1, 5], 1] = 2
        np.testing.assert_array_equal(score.evaluate(*args)["passed"], [True, False])
        pred[:, 21:31:2, [1, 5]] = 2
        pred[:, :, 3] = pred[:, :, 1]
        np.testing.assert_array_equal(score.evaluate(*args)["passed"], [True, False])

    def test_invalid_inputs(self):
        args = fixture()
        args[3]["contrast"][0, 0, 0, 0, 0] = 5
        with self.assertRaises(ValueError):
            score.evaluate(*args)
        args = fixture()
        args[4]["target"][3, 1] = 6
        with self.assertRaises(ValueError):
            score.evaluate(*args)
        args = fixture()
        args[2][1]["mathScores"][2, 2, 0] = np.inf
        with self.assertRaises(ValueError):
            score.evaluate(*args)
