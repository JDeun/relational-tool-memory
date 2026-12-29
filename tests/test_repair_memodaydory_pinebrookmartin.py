import unittest

import numpy as np
import rtm_repair_memodaydory_pinebrookmartin as p


class Support(unittest.TestCase):
    def test_tied(self):
        labels = np.array([[5, 2, 7, 9, 11], [6, 2, 0, 8, 3]])
        mass = np.ones_like(labels, dtype=float)
        np.testing.assert_array_equal(p.vote(labels, mass), [2, 0])

    def test_joint(self):
        rng = np.random.default_rng(173156001)
        m = rng.random((512, 5))
        labels = rng.random(m.shape).argsort(1)
        m[:64] = 1 + rng.random((64, 5)) * 3e-11
        w = np.take_along_axis(m, labels.argsort(1), 1)
        np.testing.assert_array_equal(p.vote(labels, m), p.t.vote(w))

    def test_cases(self):
        model = p.c.fit(173156002)
        for k in range(8):
            p.trial(173156101 + k, k, model, 64)
