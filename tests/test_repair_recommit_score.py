import unittest

import numpy as np
import rtm_repair_recommit_score as s


class Ceiling(unittest.TestCase):
    def test_weights_and_oracle(self):
        shape = s.p.p.prev.PATH
        index = np.array(list(np.ndindex(8, 2, 8)))
        index[:, 2] %= 2
        bank = np.zeros((2, 13, 128, 83), np.int8)
        bank[:, 4, :, 0] = 1 - 2 * index[:, 2]
        op = np.zeros((4, 5), int)
        op[2, 1] = 4
        w = np.ones(shape[:-1]) / 544
        state = np.full(shape, 2)
        state[..., ::2] = 1
        result = s.upper(index, bank, state, op, w)
        np.testing.assert_allclose(result, 0.25)
        bank[:, 4, :, 1] = bank[:, 4, :, 0]
        np.testing.assert_allclose(s.upper(index, bank, state, op, w)[:, 0], 0)
