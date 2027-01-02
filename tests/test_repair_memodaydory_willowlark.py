import unittest

import numpy as np
import rtm_repair_memodaydory_willowlark as r


class Replay(unittest.TestCase):
    def test_preference(self):
        a = [None] * 11
        np.testing.assert_array_equal(
            r.preference([a + [[2.0, 1.0, 3.0]], a + [[1.0, 2.0, 3.0]]]), [True, False]
        )

    def test_rank(self):
        keys = r.world.ranks(np.random.default_rng(129721001))
        np.testing.assert_array_equal(
            np.sort(keys, axis=1), np.tile(np.arange(8), (16, 1))
        )
