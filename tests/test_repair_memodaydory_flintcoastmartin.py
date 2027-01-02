import unittest

import numpy as np
import rtm_repair_memodaydory_flintcoastmartin as i


class Transfer(unittest.TestCase):
    def test_path(self):
        rng = np.random.default_rng(173956001)
        p = rng.random((4, 128, 3))
        y = rng.random(p.shape)
        for beta in (-1, 0, 0.3, 1):
            np.testing.assert_allclose(
                i.update(i.prior(p, beta), y), i.explicit(p, y, beta), atol=2e-12
            )

    def test_prior(self):
        lik = np.ones((4, 16, 3))
        p = i.prior(lik, 1)
        np.testing.assert_allclose(p, 1 / 3)
        i.update(p, lik)
        np.testing.assert_allclose(p, 1 / 3)

    def test_cases(self):
        tr = i.c.fit(173956002)
        beta = i.train(173956002, tr[0], 1024)
        for k in range(8):
            i.trial(173956101 + k, k, tr, beta, 64)
