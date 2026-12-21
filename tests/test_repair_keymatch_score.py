import unittest

import numpy as np
import rtm_repair_keymatch_score as score


class Grade(unittest.TestCase):
    def test_signed_cases(self):
        edge = np.ones((48, 2, 16))
        edge[2, 1, 4] = -1
        values = np.zeros((2, 11, 48, 2, 2, 16))
        values[:, 0] = 1
        values[:, 1] = -1
        values[:, 2] = 1e-12
        sign, rate = score.grade(values, edge)
        self.assertTrue((sign[:, 2:] == 0).all())
        np.testing.assert_allclose(rate[:, 2:], 0.61375)
        np.testing.assert_allclose(rate[:, 0, 2, :, 1, 4], 0.4)
        np.testing.assert_allclose(rate[:, 1, 2, :, 1, 4], 0.8275)
        np.testing.assert_allclose(rate[:, 0, 2, :, 0, 4], 0.8275)
        with self.assertRaises(ValueError):
            score.grade(values[:, :, 0], edge)
        with self.assertRaises(ValueError):
            score.grade(values, edge * 1.5)

    def test_temporal_alignment(self):
        rng = np.random.default_rng(681703)
        t = rng.random((2, 16, 15, 48)).argsort(-1).reshape(2, 16, 720)
        i = score.src.occurrences(t)
        np.testing.assert_array_equal(
            np.take_along_axis(t, i, -1), np.broadcast_to(np.arange(48), i.shape)
        )
        np.testing.assert_array_equal(
            i // 48, np.broadcast_to(i[..., :1] // 48, i.shape)
        )
