import unittest

import numpy as np
import rtm_repair_querytrust_score as score


class TransferScoring(unittest.TestCase):
    def test_roles(self):
        i = np.array(list(np.ndindex(8, 2, 8)))
        i[:, 2] %= 2
        state = np.zeros((17, 4, 2, 2, 2, 7, 16), np.int8)
        state[..., 6, :] = 1
        bank = np.zeros((2, 4, 25, 128), np.int8)
        bank[:, 1, 23] = 1 - 2 * i[:, 2]
        bank[:, :, 24] = 2 * i[:, 2] - 1
        mass = np.full((2, 5, 5, 17), 1 / 17.0)
        got = score.evaluate(bank, state, mass, i, np.ones(2, bool))
        np.testing.assert_allclose(got["delta"][0, 0], [0.5, 0.5, 0.5, 0.5, 1, 0.5])
        self.assertFalse(got["accepted"].any())
