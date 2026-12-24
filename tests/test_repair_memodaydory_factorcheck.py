"""Synthetic, permuted bilingual pairs for the scalar route factor audit."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_factorcheck import check


def panel():
    layout = (19 * np.arange(32).reshape(8, 4) + 5) % 32
    context = layout // 4
    conflict = (layout // 2 % 2) == context % 2
    english = layout % 2 == 0
    a = context % 4 < 2
    yes = np.stack((a, a ^ conflict), -1)
    # Unequal paired baselines cancel only after all four cells are combined.
    scores = np.broadcast_to(
        np.arange(14, dtype=np.float32)[:, None, None, None], (14, 8, 4, 2)
    ).copy()
    scores[11, ..., 1] += np.where(a, 2, -2) * np.where(conflict, 2, 1)
    return scores, yes, conflict, english, layout


def margins(scores):
    d = np.subtract(scores[..., 0], scores[..., 1], dtype=np.float64)
    return np.stack(
        ((d[8] - d[11]) / 2, (d[8] + d[11]) / 2, *d[[0, 1, 2, 3, 5, 8, 10, 11, 12]])
    )


def run(scores, *inputs):
    return check(scores, margins(scores), *inputs)


class FactorCheck(unittest.TestCase):
    def test_tied_controls_and_signed_orientation(self):
        data = panel()
        result = run(*data)
        self.assertTrue(result["promising"])
        for key in ("auc", "english", "korean", "paired"):
            self.assertEqual(result[key], [1, 1] + [0.5] * 7 + [1, 0.5])
        self.assertEqual(result["orientation"], [16] + [0] * 10)
        self.assertEqual(result["zeros"], [0, 0] + [16] * 7 + [0, 16])
        json.dumps(result, allow_nan=False)
        scores, yes, conflict, english, layout = data
        opposite = run(scores[..., ::-1], yes, conflict, english, layout)
        self.assertEqual(opposite["orientation"], [0, 16] + [0] * 7 + [16, 0])
        self.assertEqual(opposite["auc"], result["auc"])
        scores.fill(0)
        null = run(*data)
        self.assertEqual(null["zeros"], [16] * 11)
        self.assertEqual(null["paired"], [0.5] * 11)
        self.assertFalse(null["promising"])

    def test_matched_pairs_are_not_all_pairs(self):
        scores, yes, conflict, english, layout = panel()
        c = layout // 4
        scores[0, ..., 0] = np.where(yes[..., 0], 1, -1) * (
            2 * c + ((c > 0) & conflict)
        )
        result = run(scores, yes, conflict, english, layout)
        # Across 64 pairs there are 28 wins against earlier contexts,
        # seven within-context wins and one tie. Matching keeps only eight.
        self.assertEqual(result["auc"][2], 35.5 / 64)
        self.assertEqual(result["paired"][2], 7.5 / 8)
        self.assertEqual(result["orientation"][2], 14)
        self.assertEqual(result["zeros"][2], 2)

    def test_language_veto_and_allowed_language_tie(self):
        scores, yes, conflict, english, layout = panel()
        scores[11, ..., 1] = 11 + np.where(
            english, np.where(conflict, 2, 4), np.where(conflict, 6, 1)
        )
        result = run(scores, yes, conflict, english, layout)
        self.assertEqual(result["auc"][0], 0.75)
        self.assertEqual(result["english"][0], 0)
        self.assertEqual(result["korean"][0], 1)
        self.assertEqual(result["paired"][0], 0.5)
        self.assertFalse(result["promising"])
        scores[11, ..., 1][english] = 13
        result = run(scores, yes, conflict, english, layout)
        self.assertEqual(result["english"][0], 0.5)
        self.assertTrue(result["promising"])

    def test_all_required_overall_wins_are_strict(self):
        for index in (0, 1, 2, 3, 5, 8, 12):
            data = panel()
            data[0][index] = data[0][11, ..., ::-1]
            with self.subTest(index=index):
                self.assertFalse(run(*data)["promising"])

    def test_invalid_inputs_and_mutations(self):
        scores, yes, conflict, english, layout = panel()
        d = margins(scores)
        for j in range(11):
            bad = d.copy()
            bad[j, 0, 0] += 1e-7
            with self.subTest(j=j), self.assertRaises(ValueError):
                check(scores, bad, yes, conflict, english, layout)
        for i, bad in enumerate(
            (
                scores.astype(float),
                d.astype(np.float32),
                yes.astype(int),
                ~conflict,
                ~english,
                layout * 0,
            )
        ):
            args = [scores, d, yes, conflict, english, layout]
            args[i] = bad
            with self.subTest(i=i), self.assertRaises(ValueError):
                check(*args)
        with self.assertRaises(ValueError):
            run(scores, yes ^ english[..., None], conflict, english, layout)
        with self.assertRaises(ValueError):
            run(scores, np.zeros_like(yes), np.zeros_like(conflict), english, layout)
        scores[13, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            check(scores, d, yes, conflict, english, layout)
