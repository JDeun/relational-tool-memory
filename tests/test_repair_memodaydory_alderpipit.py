import unittest

import numpy as np
import rtm_repair_memodaydory_alderpipit as j


class Tree(unittest.TestCase):
    def test_condition(self):
        rng = np.random.default_rng(92399001)
        p = j.h.unit(rng.random(16))
        mem, k, base = j.write(p, j.f.S)
        self.assertEqual(mem.shape, (16, 7))
        q = j.restore(mem, k)
        ix = 15 ^ np.arange(16)[:, None] ^ np.arange(16)[None, :]
        np.testing.assert_allclose(q, base["tree"][ix])
