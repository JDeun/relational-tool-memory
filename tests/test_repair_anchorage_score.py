import unittest

import numpy as np
import rtm_repair_anchorage_score as score


class Survey(unittest.TestCase):
    def test_unseen_change(self):
        obs = score.src.NODES[(score.src.NODES != 2).all(1)]
        mass = score.distributions(obs)
        np.testing.assert_allclose(mass.sum(-1), 1)
        np.testing.assert_allclose(mass[0], score.src.prior(obs) * 2)
        np.testing.assert_allclose(
            (mass[[3, 4], 0] @ obs) / (4 / 7 * 0.8), [[-1, 1, 1, 1], [-1, -1, -1, 1]]
        )

    def test_defeat_by_second_reader(self):
        pair = np.arange(128).reshape(64, 2) % 8
        rate = np.full((1, 1, 2, 19, 64), 0.52)
        rate[:, :, 0, 0] = 0.55
        rate[:, :, 1, 13] = 0.56
        rate[:, :, :, [8, 18]] = 0.58
        out = score.compare(rate, pair, np.ones((2, 2), bool))
        np.testing.assert_array_equal(out["unique"], np.eye(2, dtype=bool))
        self.assertTrue((out["versusExact"] < 0).all())
