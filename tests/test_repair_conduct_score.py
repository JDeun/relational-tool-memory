import unittest

import numpy as np
import rtm_repair_conduct_score as s


class Direction(unittest.TestCase):
    def test_affine(self):
        x = np.zeros((4, 128, 2, 6))
        w = np.full((4, 128), 0.25)
        side = np.arange(128) % 2
        correct = (1 - 2 * side[:, None]) * np.array([1, -1])
        x[..., 0] = correct
        x[..., 2] = correct * 3
        x[..., 3] = -correct * 3
        x[..., 4] = -correct * 4
        np.testing.assert_allclose(
            s.score(x, side, w), [1, 1, 1, 0, 1, 3, 4, 3, 0, 1, 0.5, 1, 0, 0.5, 0]
        )
        self.assertFalse(s.score(x * 0, side, w)[:4].any())
