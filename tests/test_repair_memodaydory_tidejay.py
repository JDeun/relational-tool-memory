import unittest

import numpy as np
import rtm_repair_memodaydory_tidejay as t


class Isolation(unittest.TestCase):
    def test_swap(self):
        rng = np.random.default_rng(985221)
        params = t.b.initialize()
        model = (
            None,
            None,
            (
                params,
                {
                    "bayes": np.array([0.4, -0.2]),
                    "isolated": np.array([0.5, -0.25]),
                    "duo": np.zeros(6),
                },
            ),
        )
        e = rng.normal(size=(6, 8, 4, 3))
        e[:, :, :, 1] = 0.2
        e[:, :, :, 2] = 0
        h = np.full((24, 4), 0.25)
        v = rng.normal(size=h.shape) * 0.01
        swapped = t.swap(model, (e, h, v))
        for j in range(4):
            y = np.roll(e, -1, axis=0)
            y[:, :, j] = e[:, :, j]
            expected = t.b.extra((y, h, v), model[2])
            for k in expected:
                np.testing.assert_allclose(expected[k][j::4], swapped[k][j::4])
