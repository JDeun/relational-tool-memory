"""Synthetic paired-source replay with hand-counted gains, losses and ties."""

import json
import unittest
from math import log

import numpy as np
from rtm_repair_memodaydory_pairbiascheck import verify


def _fixture():
    plain = [(3, 1), (0, 1), (1, 1), (-3, -1)]
    modes = [
        plain,
        [(1, -1), (0, 1), (1, 1), (-1, 1)],
        [(1, -1), (-0.5, 0.5), (0, 0), (-1, 1)],
        [(1, -1), (0.5, 0.5), (1, 1), (-1, 1)],
        [(-1, 1), (0, 1), (1, 1), (1, -1)],
    ]
    scores = np.tile(np.array(plain, np.float32), (12, 8, 1, 1))
    derived = np.tile(np.array(modes, np.float64)[:, None, None], (1, 12, 8, 1, 1))
    yes = np.tile(np.array([[1, 0], [0, 1], [1, 1], [0, 0]], bool), (8, 1, 1))
    conflict = np.tile(np.array([1, 1, 0, 0], bool), (8, 1))
    english = np.tile(np.array([1, 0, 1, 0], bool), (8, 1))
    return scores, derived, yes, conflict, english


class PairBiasCheck(unittest.TestCase):
    def test_hand_counted_modes(self):
        counts = json.loads(json.dumps(verify(*_fixture())))
        per_batch = {
            "hits": [7, 7, 5, 6, 5],
            "conflictHits": [3, 4, 4, 3, 2],
            "invariantHits": [4, 3, 1, 3, 3],
            "englishHits": [3, 4, 2, 4, 2],
            "koreanHits": [4, 3, 3, 2, 3],
            "corrected": [0, 1, 1, 1, 0],
            "harmed": [0, 1, 3, 2, 2],
            "bothConflict": [1, 2, 2, 1, 1],
            "bothInvariant": [2, 1, 0, 1, 1],
        }
        self.assertEqual(
            counts,
            {
                key: [[8 * count] * 12 for count in values]
                for key, values in per_batch.items()
            },
        )

    def test_adjacent_float32_gaps_and_per_arm_reference(self):
        scores, derived, *labels = _fixture()
        nearest = np.float32(log(3))
        above = (
            nearest if float(nearest) > log(3) else np.nextafter(nearest, np.float32(2))
        )
        below = float(np.nextafter(above, np.float32(0)))
        above = float(above)
        self.assertLess(below, log(3))
        self.assertGreater(above, log(3))
        for arm, gap in ((2, below), (11, above)):
            scores[arm, 0, 0] = (0, gap)
            contrast = (-gap / 2, gap / 2)
            derived[:, arm, 0, 0] = [
                (0, gap),
                contrast if arm == 11 else (0, gap),
                contrast,
                contrast if arm == 11 else (gap / 2, gap / 2),
                contrast[::-1] if arm == 11 else (0, gap),
            ]
        result = verify(scores, derived, *labels)
        self.assertEqual(result["corrected"][4][2], 0)
        self.assertEqual(result["corrected"][4][11], 2)
        self.assertEqual(result["corrected"][4][0], 0)

    def test_reject_bad_values_and_tie_flip_below_tolerance(self):
        for invalid in (float("nan"), float("inf"), -2e-12, 1e-16):
            with self.subTest(value=invalid):
                args = _fixture()
                args[1][2, 11, 7, 2, 0] = invalid
                with self.assertRaises(ValueError):
                    verify(*args)
        args = _fixture()
        args[0][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            verify(*args)

    def test_reject_layout_and_inconsistent_masks(self):
        for i in range(5):
            for wrong in (_fixture()[i][:-1], _fixture()[i].astype(np.int64)):
                args = list(_fixture())
                args[i] = wrong
                with self.assertRaises(ValueError):
                    verify(*args)
        for i in (2, 3, 4):
            args = _fixture()
            args[i].flat[0] = False
            with self.assertRaises(ValueError):
                verify(*args)
