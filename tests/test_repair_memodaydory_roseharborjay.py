import unittest

import numpy as np
import rtm_repair_memodaydory_roseharborjay as b


class Joint(unittest.TestCase):
    def test_reduction(self):
        rng = np.random.default_rng(266366001)
        prior = rng.normal(size=16)
        small, wide = b.start(prior), b.start(prior, True)
        signs = []
        for n in range(1, 25):
            signs.append(int(rng.integers(2)))
            ev = rng.uniform(0.02, 0.98, 2)
            small = b.advance(small, ev, signs)
            wide = b.advance(wide, ev, signs, True)
            np.testing.assert_allclose(small, b.compress(wide, n), rtol=0, atol=1e-12)

    def test_absent(self):
        st = b.start(np.zeros(16))
        nxt = b.advance(st, np.array([0.1, 0.9]), [0], change=(1.0, 0.0))
        np.testing.assert_allclose(b.mode(nxt), [0.5, 0.5])
        self.assertAlmostEqual(nxt[0].sum(), 0.0)
