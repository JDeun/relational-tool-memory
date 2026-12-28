import unittest

import numpy as np
import rtm_repair_memodaydory_shadowchat as s


class Lookup(unittest.TestCase):
    def test_all_signs(self):
        rng = np.random.default_rng(89199001)
        k = s.f.kernel(0.6)
        w = s.h.unit(rng.random(81))
        idx = 15 ^ np.arange(16)[:, None] ^ np.arange(16)[None, :]
        np.testing.assert_allclose(s.table(k, w)[idx], k @ w)

    def test_uniform(self):
        np.testing.assert_allclose(s.table(s.f.kernel(0.61), s.h.START), 1 / 16)
