import unittest

import numpy as np
import rtm_repair_memodaydory_surfprion as m


class Odds(unittest.TestCase):
    def test_balance(self):
        prior = m.l.k.PRIOR
        w = m.balance((prior,))[0]
        self.assertAlmostEqual(w[2:].sum(), 0.5)
        self.assertAlmostEqual(prior[2:].sum(), 0.25)

    def test_contrast(self):
        rates = m.l.f.RATE.reshape(1, 12)
        q = m.l.b.pairs(rates)
        np.testing.assert_allclose(
            q[:, :, 2] - q[:, :, 1], rates[:, ::2] - rates[:, 1::2]
        )
