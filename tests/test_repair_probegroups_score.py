import unittest

import numpy as np
import rtm_repair_probegroups_score as score


class AffineVote(unittest.TestCase):
    def test_tie_directions_and_duplicates(self):
        p = np.array([1.0, 0.0, 0.2, 0.5, 0.5, 0.75, 0.8])
        ends = np.array(
            [
                [-1.0, 1.0, 0.0, 1e-12, 0.0, 0.2, 0.5],
                [1.0, -1.0, 0.0, 1e-12, -3e-12, -0.8, 0.4],
            ]
        )
        w = np.arange(1.0, 29.0).reshape(-1, 4)
        w /= w.sum(0)
        val = np.asarray([ends[0] + a * (ends[1] - ends[0]) for a in p])
        expected = np.where(abs(val) <= 1e-12, 0.0, np.sign(val)).T @ w
        np.testing.assert_allclose(score.votes(p, w, ends), expected, atol=1e-14)

    def test_screen_excludes_only_primary(self):
        shape = (2, 6, 7, 2, 4, 64)
        a = np.full(shape, 0.55)
        a[:, 0, 3, 1] = 0.7
        a[:, 0, 3, 0] = 0.6
        v = np.ones((7, 2, 4))
        pair = np.arange(128).reshape(64, 2) % 8
        self.assertTrue(score.compare(a, v, pair)["candidate"].all())
        a[:, 5, 6, 1] = 0.75
        np.testing.assert_allclose(score.compare(a, v, pair)["gap"], -0.05)
