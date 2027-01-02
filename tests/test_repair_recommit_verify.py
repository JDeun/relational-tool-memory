import unittest

import numpy as np
import rtm_repair_recommit_verify as v


class Independent(unittest.TestCase):
    def test_envelope(self):
        rng = np.random.default_rng(7278)
        shape = v.p.p.prev.PATH
        state = rng.integers(4, size=shape)
        index = np.array(list(np.ndindex(8, 2, 8)))
        index[:, 2] %= 2
        bank = rng.integers(-1, 2, (2, 13, 128, 83), dtype=np.int8)
        mass = rng.dirichlet(np.ones(17), size=(5, 5))
        w = v.p.p.prev.dev.probabilities(mass)
        exemplar = np.array(
            [[0, 1, 5, 9, 11], [0, 2, 6, 10, 12], [0, 3, 7, 10, 11], [0, 4, 8, 9, 12]]
        )
        x = v.s.upper(index, bank, state, exemplar, w)
        y, b = v.envelope(index, bank, state, mass)
        np.testing.assert_allclose(x, y, atol=1e-12)
        np.testing.assert_allclose(b, w.ravel(), atol=1e-12)
