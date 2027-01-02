"""Synthetic checks of matched source assignment and factorial score contrasts."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayfactor_score as score


def fixture():
    future = np.tile([6, 2], (64, 4, 1))
    choice = np.zeros(64, dtype=np.int64)
    source = np.arange(64) // 32
    truth = {
        "source": source,
        "target": np.repeat(np.where(source, 2, 6)[:, None], 4, axis=1),
    }
    native = np.tile(np.array([2, 6, 2, 6, 2, 2, 6])[:, None], (4, 2, 64, 1, 4))
    pred = native.copy()
    # Reader A always follows the instruction. Reader B follows it on
    # different numbers of orders in each group, model and condition.
    joint = np.array(
        [
            [[50] * 4, [50] * 4],
            [[40] * 4, [40] * 4],
            [[32, 36, 39, 40], [31, 36, 40, 40]],
            [[30] * 4, [30] * 4],
        ]
    )
    follow = np.arange(64) < joint[..., None]
    pred[:, :, :, 2] = np.where(follow.reshape(4, 2, 64, 4), 2, 6)
    pred[:, :, :, 5] = pred[:, :, :, 2]
    lock = {
        "pred": pred,
        "native": native,
        "contrast": native[:, :, :, 1:5].reshape(4, 2, 64, 2, 2, 4).copy(),
        "trainJoint": np.array([[0, 1005, 1024], [0, 1004, 1024]]),
    }
    raw = []
    for model in range(2):
        math = np.zeros((4, 64, 7, 8), dtype=np.float32)
        for cell in range(4):
            math[cell, cell + model :, :, 4] = 1
        raw.append({"mathScores": math, "arithmetic": np.full((4, 64), 4)})
    return future, choice, raw, lock, truth


class FactorScoreTest(unittest.TestCase):
    def test_report_stacks_all_cells_in_order(self):
        future, choice, raw, lock, truth = fixture()
        pins = {n: str(n) for n in range(8803, 8808)}
        inputs = [{"future": future}, {"choice": choice}, *raw, lock]
        with (
            patch.object(score.data, "PINS", pins),
            patch.object(score.data, "read", side_effect=lambda n: inputs[n - 8803]),
            patch.object(score.data, "labels", return_value=truth) as labels,
        ):
            meta, result = score.report()
        labels.assert_called_once_with()
        self.assertEqual(meta["run"], 8808)
        self.assertEqual(meta["sources"], list(pins.values()))
        self.assertEqual(result["target"].shape, (4, 64, 4))
        self.assertEqual(result["instructed"].shape, (4, 2, 8, 2))
        self.assertEqual(result["byGroup"].shape, (4, 2, 8, 4))
        np.testing.assert_array_equal(result["correctSources"], [32] * 4)
        np.testing.assert_array_equal(result["joint"][:, 0, 1], [200, 160, 147, 120])
        np.testing.assert_array_equal(result["hits"][:, :, 8], 128)
        np.testing.assert_array_equal(
            result["arithmeticHits"][:, 1, 1], [63, 62, 61, 60]
        )
        for name in ("damagedMatch", "restoredMatch"):
            np.testing.assert_array_equal(result[name], np.full((4, 2), 256))
        for name in ("passed", "directWin"):
            np.testing.assert_array_equal(result[name], np.zeros((4, 2), dtype=bool))

    def test_signed_effects_and_group_consistency(self):
        result = score.summarize(*fixture())
        self.assertEqual(result["effects"].shape, (2, 8, 4))
        np.testing.assert_array_equal(
            result["conditional"][0, 1] * 256, [40, 27, 53, 40]
        )
        np.testing.assert_array_equal(
            result["effects"][0, 1] * 256, [33.5, 46.5, 13, 13]
        )
        np.testing.assert_array_equal(
            result["groupDiff"][:, 1] * 64, [[8, 4, 1, 0], [9, 4, 0, 0]]
        )
        np.testing.assert_array_equal(result["effects"][:, 2:], 0)
        np.testing.assert_array_equal(result["hypothesis"], [True, False])
        np.testing.assert_array_equal(
            result["trainGap"] * 1024, [[0, 205, 0], [0, 204, 0]]
        )
        np.testing.assert_array_equal(result["trainFail"], [True, False])

    def test_threshold_and_reversed_effect(self):
        args = fixture()
        pred = args[3]["pred"]
        pred[2, 0, 8, 2, 0] = 2  # Wording loss exceeds symbol loss by only 12 / 256.
        result = score.summarize(*args)
        self.assertEqual(result["effects"][0, 1, 2], 12 / 256)
        np.testing.assert_array_equal(result["hypothesis"], [False, False])
        pred[[1, 2]] = pred[[2, 1]]
        reverse = score.summarize(*args)
        np.testing.assert_array_equal(reverse["groupDiff"], -result["groupDiff"])
        np.testing.assert_array_equal(
            reverse["effects"][..., 2], -result["effects"][..., 2]
        )
        np.testing.assert_array_equal(reverse["hypothesis"], [False, False])

    def test_invalid_cell_count_and_training_counts(self):
        args = fixture()
        args[3]["trainJoint"][0, 1] = 1025
        with self.assertRaises(ValueError):
            score.summarize(*args)
        args = fixture()
        args[2][0]["mathScores"] = args[2][0]["mathScores"][:3]
        with self.assertRaises(ValueError):
            score.summarize(*args)
