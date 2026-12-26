"""Controlled signed contrasts for the two-source ranking diagnostic."""

import unittest

import numpy as np
from rtm_repair_memodaydory_factor import grade, project


def _mock(shuffle=False):
    # Each synthetic situation has two questions in both languages.
    layout = np.arange(32).reshape(8, 4)
    if shuffle:
        layout = (layout * 13 + 7) % 32
    case = layout // 4
    english = layout % 2 == 0
    conflict = (layout // 2) % 2 == case % 2
    a = np.where(conflict, case % 4 < 2, case >= 4)
    yes = np.stack((a, a ^ conflict), axis=-1)
    scores = np.zeros((14, 8, 4, 2), np.float32)
    sign = np.where(a, 1, -1)
    # |d8| is constant. T is signed, with magnitude two only on conflicts.
    scores[8, ..., 0] = sign
    scores[11, ..., 0] = np.where(conflict, -3, 1) * sign
    return scores, yes, conflict, english, layout


def _evaluate(scores, *labels):
    return grade(scores, project(scores), *labels)


class Factor(unittest.TestCase):
    def test_signed_order_and_precision(self):
        scores = np.empty((14, 8, 4, 2), np.float32)
        for i in range(14):
            scores[i, ..., 0] = 2**24
            scores[i, ..., 1] = -(i + 1)
        # Subtracting in single precision would lose the low bit.
        values = project(scores)
        self.assertEqual(values.shape, (11, 8, 4))
        self.assertEqual(values.dtype, np.float64)
        reference = [-1.5, 2**24 + 10.5]
        reference += [2**24 + i + 1 for i in (0, 1, 2, 3, 5, 8, 10, 11, 12)]
        np.testing.assert_array_equal(
            values, np.broadcast_to(np.array(reference)[:, None, None], values.shape)
        )
        np.testing.assert_array_equal(values[0] + values[1], values[7])
        np.testing.assert_array_equal(values[1] - values[0], values[9])
        np.testing.assert_array_equal(project(scores[..., ::-1]), -values)

    def test_winning_ranking_and_orientation(self):
        answer = _evaluate(*_mock())
        self.assertTrue(answer["promising"])
        for metric in ("auc", "english", "korean", "paired"):
            self.assertEqual(len(answer[metric]), 11)
            self.assertEqual(answer[metric][0], 1.0)
            self.assertEqual(answer[metric][2], 0.5)
            self.assertEqual(answer[metric][7], 0.5)
        self.assertEqual(answer["orientation"][0], 16)
        self.assertEqual(answer["orientation"][2], 0)
        self.assertEqual(answer["zeros"][0], 0)
        self.assertEqual(answer["zeros"][2], 16)
        scores, *labels = _mock()
        opposite = _evaluate(-scores, *labels)
        self.assertEqual(opposite["auc"], answer["auc"])
        self.assertEqual(opposite["orientation"][0], 0)

    def test_strict_gain_over_each_registered_control(self):
        for control in (0, 1, 2, 3, 5, 8, 12):
            with self.subTest(control=control):
                scores, yes, conflict, english, layout = _mock()
                scores[control, ..., 0] = conflict
                if control == 8:
                    # Preserve T while making d8 an equally good ranking.
                    scores[11, ..., 0] = (
                        conflict - 4 * np.where(yes[..., 0], 1, -1) * conflict
                    )
                result = _evaluate(scores, yes, conflict, english, layout)
                self.assertEqual(result["auc"][0], 1.0)
                self.assertFalse(result["promising"])

    def test_weak_language_vetoes_overall_gain(self):
        for weak_english in (True, False):
            scores, yes, conflict, english, layout = _mock(True)
            weak = english == weak_english
            magnitude = np.where(
                weak, np.where(conflict, 1, 2), np.where(conflict, 4, 0)
            )
            scores[11, ..., 0] = scores[8, ..., 0] - 2 * magnitude
            result = _evaluate(scores, yes, conflict, english, layout)
            self.assertEqual(result["auc"][0], 0.75)
            self.assertEqual(result["english"][0], float(not weak_english))
            self.assertEqual(result["korean"][0], float(weak_english))
            self.assertFalse(result["promising"])
            # Equality is permitted for a single language, unlike pooled AUROC.
            magnitude[weak] = 1
            scores[11, ..., 0] = scores[8, ..., 0] - 2 * magnitude
            tied = _evaluate(scores, yes, conflict, english, layout)
            self.assertEqual(tied["auc"][0], 0.875)
            self.assertTrue(tied["promising"])

    def test_shuffled_matching_and_half_ties(self):
        for shuffled in (False, True):
            scores, yes, conflict, english, layout = _mock(shuffled)
            group = layout // 8
            magnitude = np.where(
                conflict, np.array([1, 3, 5, 7])[group], np.array([0, 2, 5, 8])[group]
            )
            scores[11, ..., 0] = scores[8, ..., 0] - 2 * magnitude
            result = _evaluate(scores, yes, conflict, english, layout)
            # Matched scores 1, 1, 1/2, 0. Pooled ranks 1, 2, 2.5, 3 of four.
            self.assertEqual(result["paired"][0], 2.5 / 4)
            self.assertEqual(result["auc"][0], 8.5 / 16)
            self.assertEqual(result["orientation"][0], 8)

    def test_reject_tampering(self):
        scores, *labels = _mock(True)
        for i in range(11):
            altered = project(scores)
            altered[i, 2, 3] += 1
            with self.subTest(index=i), self.assertRaises((ValueError, AssertionError)):
                grade(scores, altered, *labels)
        for wrong in (
            scores[1:],
            scores.astype(np.float64),
            np.full_like(scores, np.nan),
        ):
            with self.assertRaises(ValueError):
                project(wrong)
        for i in (1, 2, 3, 4):
            inputs = list(_mock(True))
            inputs[i].flat[0] = not inputs[i].flat[0] if i < 4 else inputs[i].flat[1]
            with self.subTest(field=i), self.assertRaises((ValueError, AssertionError)):
                _evaluate(*inputs)
