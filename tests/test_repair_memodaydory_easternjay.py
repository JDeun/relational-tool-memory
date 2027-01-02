import unittest

import numpy as np
import rtm_repair_memodaydory_easternjay as t


class Fallback(unittest.TestCase):
    def test_prior(self):
        x, w = t.models(np.zeros((1, 8), int))
        np.testing.assert_allclose(x, 1 / 8)
        np.testing.assert_allclose(w, 0.5)

    def test_one(self):
        x, w = t.models(np.eye(8, dtype=int))
        np.testing.assert_allclose(x.sum(-1), 1)
        np.testing.assert_allclose(w, 0.5)
        np.testing.assert_allclose(x[:, 3], 0.5 * (x[:, 1] + x[:, 2]))
