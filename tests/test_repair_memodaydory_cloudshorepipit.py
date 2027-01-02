import unittest

import numpy as np
import rtm_repair_memodaydory_cloudshorepipit as a


class Sources(unittest.TestCase):
    def test_no_evidence(self):
        p = a.posterior(np.zeros((3, 5, 4)))
        np.testing.assert_allclose(p.sum(0), [0.5, 1 / 6, 1 / 6, 1 / 6])
        self.assertEqual(
            list(a.predictive(np.zeros((3, 5, 4)), np.zeros((3, 5, 4)))), [0, 0]
        )

    def test_factorization(self):
        rng = np.random.default_rng(243166001)
        pos = tuple(rng.normal(size=s) for s in (12, (3, 12), (3, 12)))
        neg = (-pos[0], rng.normal(size=(3, 12)), rng.normal(size=(3, 12)))
        post = a.posterior(rng.normal(size=(3, 5, 4)))
        exact = a.enumerate_states(pos, neg, post)
        for x, y in zip(exact, a.contract(pos, neg, post, "memory"), strict=True):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)
        self.assertGreater(
            abs(exact[1] - a.contract(pos, neg, post, "factor")[1]).max(), 0.0001
        )

    def test_isolation(self):
        seed = 243166001
        for j in (0, 1):
            self.assertEqual(
                sum(a.fault(seed + 100 * k, k) != 0 for k in range(j, 8, 2)), 2
            )
        self.assertEqual(len(set(a.schedule())), 42)

    def test_full_path(self):
        seed = 243166001
        model = a.unpack(a.train(seed)["params"])
        for k in (0, 1, 3, 6, 7):
            pack = a.trial(seed + 100 * k, k, 256, model)
            self.assertEqual(pack["paths"]["memory"], pack["paths"]["rebuild"])
