import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_learning as study


class LearningTest(unittest.TestCase):
    def test_teacher_error_uses_training_rows_only(self):
        teacher = np.array([[0.5, 0.75, np.nan]] * 3)
        counts = np.array([[768, 2304, 0]] * 3)
        prior = np.full((3, 7, 3), 0.5)
        before = np.full((3, 6, 3, 4), 0.75)
        after = before.copy()
        after[:, :, 0, 0] = 0.5
        after[:, :, 2, 0] = np.nan
        e = study.errors(teacher, counts, prior, before, after)
        self.assertEqual(e.shape, (3, 4, 3))
        np.testing.assert_allclose(e[:, :, 0], 0.75 * np.log(3) ** 2)
        np.testing.assert_allclose(e[:, :, 1], 0.25 * np.log(3) ** 2)
        np.testing.assert_array_equal(e[:, :, 2], 0.0)
        counts[0, 2] = 1
        with self.assertRaises(ValueError):
            study.errors(teacher, counts, prior, before, after)

    def test_invalid_probability_on_training_row(self):
        teacher = np.array([[0.0], [1.0], [0.1]])
        with self.assertRaises(ValueError):
            study.errors(
                teacher,
                np.full((3, 1), 3072),
                np.full((3, 7, 1), 0.5),
                np.full((3, 6, 1, 4), 0.5),
                np.full((3, 6, 1, 4), 0.5),
            )
