import itertools
import unittest

import numpy as np
import rtm_repair_memodaydory_riverstoneswift as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(201156001 + 50)
        for k in range(8):
            m.trial(201156001 + 100 * k, k, trained, 32)

    def test_sum(self):
        from itertools import product

        delta = np.array([[0.3, -0.2], [0.5, 0.4], [-0.6, 0.2]])
        prior = np.array([0.6, 0.4])
        total = np.zeros((3, 2, 2))
        for j in range(2):
            for path in product(range(2), repeat=3):
                mass = (
                    prior[j]
                    * 0.5
                    * np.exp(sum((1 - 2 * z) * delta[k, j] for k, z in enumerate(path)))
                )
                mass *= np.prod(
                    [0.8 if r == s else 0.2 for r, s in itertools.pairwise(path)]
                )
                for k, z in enumerate(path):
                    total[k, z, j] += mass
        np.testing.assert_allclose(
            total / total[0].sum(), m.belief(delta, prior, 0.2), atol=1e-14, rtol=0
        )

    def test_prior(self):
        beta, p = m.dictionary()
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertEqual(beta.shape, (862, 22))
        np.testing.assert_allclose(np.abs(beta).sum(1), 1.0)
