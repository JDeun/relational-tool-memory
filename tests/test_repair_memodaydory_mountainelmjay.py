import unittest

import numpy as np
import rtm_repair_memodaydory_mountainelmjay as d


class Last(unittest.TestCase):
    def test_point(self):
        np.testing.assert_allclose(
            d.gain(np.eye(3), np.ones(3) * 0.9, d.a.d.COEF), 0, atol=1e-14
        )

    def test_uncertain(self):
        v = d.gain(np.ones((3, 3)) / 3, np.full(3, 0.9), d.a.d.COEF)
        self.assertTrue((v > 0).all())

    def test_trials(self):
        model = d.a.c.fit(176956001)
        p = d.b.training(176956001, model[0], 2048)
        for k in range(8):
            d.trial(176956101 + k, k, model, p, 64)
