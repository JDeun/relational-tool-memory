"""Synthetic two-source score checks without observed future deliveries."""

import unittest

import numpy as np
from rtm_repair_memodaydifference_check import reconstruct


class DifferenceCheckTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.scores = rng.integers(-4, 5, size=(64, 7, 5, 8)).astype(np.float32)
        self.days = np.stack([rng.permutation(8) for _ in range(64)]).reshape(64, 4, 2)

    def test_against_masked_argmax(self):
        scores = self.scores[:, :, :4].astype(np.float64)
        views = []
        for first in (1, 3):
            pair = scores[:, first : first + 2].transpose(0, 2, 1, 3)
            views.extend([pair, pair - pair[..., ::-1, :]])
        views.append(np.broadcast_to(scores[:, 0, :, None, :], views[0].shape))
        values = np.stack(views)
        keep = (np.arange(8) == self.days[..., None]).any(axis=-2)
        restricted = np.where(keep[..., None, :], values, -np.inf)
        expected = np.stack([values.argmax(-1), restricted.argmax(-1)])
        actual = reconstruct(self.scores, self.days)
        np.testing.assert_array_equal(actual, expected, strict=True)
        self.scores[:, 5:] = 1000
        self.scores[:, :, 4] = -1000
        np.testing.assert_array_equal(
            reconstruct(self.scores, self.days[..., ::-1]), actual
        )

    def test_tie_and_float64_subtraction(self):
        self.days[:] = [5, 2]
        self.scores.fill(0)
        tied = reconstruct(self.scores, self.days)
        self.assertTrue((tied[0] == 0).all())
        self.assertTrue((tied[1] == 2).all())
        # In float32 the two A-B differences both round to 2**25.
        self.scores[:, 1, :, [2, 5]] = 2**25
        self.scores[:, 2, :, 2] = 1
        pred = reconstruct(self.scores, self.days)
        self.assertTrue((pred[:, 0, :, :, 0] == 2).all())
        self.assertTrue((pred[:, 1, :, :, 0] == 5).all())
        self.assertTrue((pred[1, 1, :, :, 1] == 2).all())

    def test_bad_geometry_and_days(self):
        for days in (
            self.days[0],
            self.days + 8,
            self.days[..., [0, 0]],
            self.days.astype(float),
        ):
            with self.assertRaises(ValueError):
                reconstruct(self.scores, days)
        self.scores[1, 1, 0, 0] = np.nan
        for scores in (self.scores[:1], self.scores):
            with self.assertRaises(ValueError):
                reconstruct(scores, self.days)
