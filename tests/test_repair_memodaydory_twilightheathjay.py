import unittest

import numpy as np
import rtm_repair_memodaydory_twilightheathjay as f


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.bank, _ = f.fit(155656001, 128)

    def test_transfer(self):
        for k in f.m.CASES:
            row = f.trial(155656100 + k, k, self.model, self.bank, 32)
            self.assertLess(row["error"], 2.0e-12)

    def test_no_peer(self):
        tags, likes, *_ = f.devices(155656201, 32, 4, self.model.base.plan, self.bank)
        priors, _, _ = f.predict(self.model._replace(eps=1.0), tags, likes[:-1])
        np.testing.assert_allclose(priors["fresh"], priors["memory"])

    def test_independent_marginal(self):
        _tags, likes, *_ = f.devices(155656301, 32, 3, self.model.base.plan, self.bank)
        r = self.model.base.prior.ravel()
        for eta in f.RATES:
            np.testing.assert_allclose(f.local(likes, r, eta) @ r, likes @ r)
