import unittest

import numpy as np
import rtm_repair_memodaydory_greywicktern as c


class Final(unittest.TestCase):
    def test_pair(self):
        z = c.draw(176756001, 0, 128, c.a.d.COEF)
        y = c.draw(176756001, 6, 128, c.a.d.COEF)
        np.testing.assert_array_equal(z[3], y[3])
        self.assertTrue((z[4] != y[4]).any())

    def test_uniform(self):
        np.testing.assert_allclose(c.norm(np.ones((3, 3))), 1 / 3)

    def test_trials(self):
        model = c.a.c.fit(176756002)
        p = c.b.training(176756002, model[0], 2048)
        for k in range(8):
            c.trial(176756101 + k, k, model, p, 64)
