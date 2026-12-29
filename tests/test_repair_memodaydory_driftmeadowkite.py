import unittest

import numpy as np
import rtm_repair_memodaydory_driftmeadowkite as r


class Shift(unittest.TestCase):
    def test_matrix(self):
        log = r.fixture(np.random.default_rng(172756001), np.ones(128))
        lik = r.f.evidence(log, r.d.COEF)
        np.testing.assert_allclose(
            r.posterior(lik) @ r.f.SIG, r.f.filter3(lik), atol=1e-12
        )

    def test_no_effect(self):
        lik = np.ones((8, 128, 3))
        np.testing.assert_allclose(r.posterior(lik), 1 / 3, atol=1e-12)

    def test_cases(self):
        model = r.c.fit(172756002)
        for k in range(8):
            r.trial(172756101 + k, k, model, 64)
