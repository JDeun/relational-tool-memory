import unittest

import numpy as np
import rtm_repair_memodaydory_lilacgrovehawk as j


class Switch(unittest.TestCase):
    def test_transition(self):
        log = np.random.default_rng(176156001).random((2, 4, 32, 3))
        for w in (0, 0.25, 0.5, 1):
            np.testing.assert_allclose(j.predict(log, w), j.explicit(log, w))

    def test_same_training(self):
        p = j.training(176156002, j.a.d.COEF, 2048)
        self.assertEqual(p[1], j.c.training(176156002, j.a.d.COEF, 2048))
        self.assertLessEqual(p[0][-1], min(p[0][1:3]))

    def test_trial(self):
        model = j.a.c.fit(176156003)
        params = j.training(176156003, model[0], 2048)
        for k in range(8):
            j.trial(176156101 + k, k, model, params, 48)
