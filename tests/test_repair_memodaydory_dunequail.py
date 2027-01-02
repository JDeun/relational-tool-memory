import unittest

import numpy as np
import rtm_repair_memodaydory_dunequail as r


class Replay(unittest.TestCase):
    def test_order(self):
        rank = r.world.ranks(np.random.default_rng(130981001))
        np.testing.assert_equal(np.sort(rank, axis=1), np.tile(np.arange(8), (16, 1)))

    def test_gate(self):
        self.assertIs(r.b, r.run.c.m.b)
        self.assertEqual(len(r.world.paths()), 12)
