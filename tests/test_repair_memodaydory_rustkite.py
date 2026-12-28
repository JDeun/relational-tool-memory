import unittest

import numpy as np
import rtm_repair_memodaydory_rustkite as r


class Replay(unittest.TestCase):
    def test_clear(self):
        a = [None] * 10
        np.testing.assert_array_equal(
            r.resetbits([a + [r.run.c.EMPTY], a + [np.eye(35)[4]]]), [True, False]
        )

    def test_rank(self):
        keys = r.world.ranks(np.random.default_rng(91))
        np.testing.assert_array_equal(
            np.sort(keys, axis=1), np.tile(np.arange(8), (16, 1))
        )
