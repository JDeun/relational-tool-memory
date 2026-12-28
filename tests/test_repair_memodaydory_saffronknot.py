import unittest

import numpy as np
import rtm_repair_memodaydory_saffronknot as e


class Flip(unittest.TestCase):
    def test_permutation(self):
        np.testing.assert_array_equal(e.FLIP[e.FLIP], np.arange(96))

    def test_observe(self):
        rng = np.random.default_rng(88599001)
        m, rho = e.train(rng)
        k = e.f.kernel(rho)
        r, g, _ = e.ledger(rng, *e.f.links(rng)[:2])
        w, n = e.beliefs(m, k, r, g)
        self.assertGreater(n, 0)
        a = e.predict(m, k, r, g, w)
        t = e.posterior(m, r)[1][:, e.FLIP]
        np.testing.assert_allclose(a["ignore"], t @ m.target, atol=1e-14)
        self.assertTrue((r.i // 2 != r.j // 2).all())
