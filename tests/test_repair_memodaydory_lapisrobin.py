import unittest

import numpy as np
import rtm_repair_memodaydory_lapisrobin as x


class Matched(unittest.TestCase):
    def test_shared(self):
        a = np.random.default_rng(7)
        b = x.copy.deepcopy(a)
        np.testing.assert_array_equal(x.world.ranks(a), x.world.ranks(b))

    def test_start(self):
        short = x.c.start(x.c.EMPTY)
        self.assertEqual(short[4], 0.0)
        self.assertEqual(x.ARMS[0], "memory")
